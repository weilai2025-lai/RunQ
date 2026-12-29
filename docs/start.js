'use strict';
let lastURL='';
function initRoute(){
 const [pagePath, params]=location.hash.slice(1).split('?');
 const [page,a,b,c,d]=pagePath.split('/');
 const p=new URLSearchParams(params);
 const number=(name,max,otherwise)=>{
   const v=p.get(name);
   return v!==null&&/^\d{1,6}$/.test(v)&&Number(v)<=max?Number(v):otherwise;
 };
 route=[page||'overview',a,b,c,d];
 if(!expNo()&&!navList().some(r=>r[0]===page))route[0]='overview';
 const i=expNo(), hw=page==='rtl';
 const cfg=options.includes(hw?d:a)?(hw?d:a):'static_kv10';
 state={module:page==='code'&&/^\d+$/.test(b)&&Number(b)>0&&Number(b)<=D.modules[cfg].length?Number(b):8,branch:i?(a==='direct24'?'direct24':'static'):cfg.split('_')[0],cfg,
   l:i?-1:Math.max(0,Math.min(27,parseInt(b)||0)),part:hw&&['row','lut','kv','bus','ops'].includes(a)?a:'row',
   rtlLayer:hw&&/^\d+$/.test(b)?Math.min(27,Number(b)):1,wait:1,tensor:'Wq',row:0,
   group:hw&&/^\d+$/.test(c)?Math.min(47,Number(c)):0,position:18,lane:5,head:0,plane:0,
   question:i===27?(a==='direct24'?13:12):1,width:10,kind:'quality',art:'q002',phase:'all', workstep:0};
 if(i)state.workstep=number('workstep',walkthrough(i,state.branch).steps.length,0);
 if(page==='explorer')Explorer.init(p,b);
 if(page==='config'&&['cache','branch'].includes(p.get('compare')))state.compare=p.get('compare');
 if(hw){
   const name=p.get('tensor');
   if(name==='classifier'||entries().some(([k])=>k===name))state.tensor=name;
   const matrix=layoutOf(state.tensor);
   state.row=number('row',matrix.rows-1,0);
   state.group=/^\d+$/.test(c)?Math.min(matrix.columns/64-1,Number(c)):0;
   for(const [k,max] of Object.entries({wait:4,position:8191,head:7,lane:127,plane:1}))state[k]=number(k,max,state[k]);
 }
 if(i===28&&Object.hasOwn(D.roster,p.get('art'))){
   state.art=p.get('art');state.kind=D.roster[state.art].dataset;
 }else if(i&&i!==28){
   state.l=number('l',256,-1);
   state.question=number('question',20,0)||state.question;
   state.group=number('g',47,0);
   const w=number('width',16,10);
   if([10,12,16].includes(w))state.width=w;
   state.signal=p.get('signal');state.metric=p.get('metric');
 }
}
function currentHash(detailed=false){
 let [k]=route;
 if(k==='explorer')return Explorer.hash();
 if(k==='code')return `#code/${state.cfg}/${state.module}`;
 if(k==='config')return `#config/${state.cfg}/${state.l}`+(state.compare&&state.compare!=='full'?'?compare='+state.compare:'');
 const i=expNo(),p=new URLSearchParams();
 let hash='#'+k;
 const keep=keys=>keys.forEach(key=>{if(state[key]!=null)p.set(key,state[key])});
 if(k==='rtl'){
   hash=`#rtl/${state.part}/${state.rtlLayer}/${state.group}/${state.cfg}`;
   if(state.tensor!=='Wq'||state.row)keep(['tensor','row']);
   if(detailed)keep(['plane','position','head','lane','wait']);
 }else if(i===28){
   if(detailed||state.art!=='q002')keep(['art']);
 }else if(i){
   if(i>=13)hash+='/'+state.branch;
   if(detailed){
     keep(['l','signal','metric','question']);
     if(i===27)keep(['width']);
     if(i===7)p.set('g',state.group);
   }
 }
 if(i&&state.workstep)keep(['workstep']);
 return hash+(p.toString()?'?'+p:'');
}
function setHash(){
 if(!location.hash&&route[0]==='overview')return;
 const url=currentHash(location.hash.includes('?'));
 if(location.hash!==url)try{history.replaceState(null,'',url)}catch(e){}
}
function render(reset=false){
 const n=expNo();
 if(reset)chrome();
 $('#main').innerHTML=n?lesson(n):({overview,code:codeGuide,experiments:indexPage,config,rtl,reproduce,access,explorer:Explorer.frame})[route[0]]();
 setHash(); lastURL=location.href;
}
function showMenu(flag=false){
 document.body.classList.toggle('menu-open',flag);
 $('#backdrop').hidden=!flag;
 $('#side').inert=!flag&&matchMedia('(max-width: 960px)').matches;
}
function go(){
 if(location.hash==='#main')return;
 $('#dialog').close();
 showMenu(false);
 initRoute();render(true);window.scrollTo(0,0);
 if(state.workstep)$('#example')?.scrollIntoView({block:'start'});
 revealArticle();
 $('#main').focus({preventScroll:true});
}
function revealArticle(){
 const scroller=$('.matrixScroll'),chosen=$('.inputlength[aria-pressed=true]');
 if(!scroller||!chosen)return;
 const {left,right}=scroller.getBoundingClientRect(),col=chosen.getBoundingClientRect();
 const start=left+$('.articleMatrix small').offsetWidth;
 if(col.left<start||col.right>right)scroller.scrollLeft+=col.left-(start+right-col.width)/2;
}
function refresh(fn,whole=false){
 const focused=document.activeElement;
 let query=focused?.dataset?.field?'[data-field="'+focused.dataset.field+'"]':
 focused?.dataset?.select?'[data-select="'+focused.dataset.select+'"][data-value="'+CSS.escape(focused.dataset.value)+'"]':
 focused?.dataset?.act?'[data-act="'+focused.dataset.act+'"]':null;
 const focusedCell=focused?.closest('.articleMatrix')?[...focused.parentNode.children].indexOf(focused):-1;
 const old=focused?.getBoundingClientRect().top;
 const samples=$$('main details').map(d=>d.open);
 const openPanes=$$('main .scroll,main .dotscroll,main .matrixScroll').map(d=>d.scrollLeft);
 fn();render(whole);
 $$('main details').forEach((d,j)=>{if(samples[j]!==undefined)d.open=samples[j]});
 $$('main .scroll,main .dotscroll,main .matrixScroll').forEach((d,j)=>{d.scrollLeft=openPanes[j]||0});
 if(query){
 const el=(focusedCell>=0&&$('.articleMatrix')?.children[focusedCell])||$(query);
 if(el){
 el.focus({preventScroll:true});
 if(old>=60&&old<innerHeight&&Math.abs(el.getBoundingClientRect().top-old)>3)window.scrollBy(0,el.getBoundingClientRect().top-old);
 }
 }
}
function change(key,val){
 if(key==='phase'){state.phase=val; $('#entries').innerHTML=indexList($('#index-find').value,val);return}
 if(key==='lang'&&$('#dialog').open)$('#dialog').close();
 const reading=key==='lang'&&expNo()&&scrollY>80;
 const sections='.lesson .walk li:not([hidden]),.lesson .caseResult:not([hidden]),.lesson .topic:not(#example),.lesson .transition';
 const locationInLesson=reading? $$(sections).findIndex(el=>el.getBoundingClientRect().bottom>100):-1;
 const top=locationInLesson<0?0:$$(sections)[locationInLesson].getBoundingClientRect().top;
 refresh(()=>{
 if(key==='lang'){
 zh=val==='zh';save('language',val);
 }else if(route[0]==='explorer'){
   if(key==='cfg'){state.cfg=val;state.branch=val.split('_')[0]}
   else Explorer.set(key,val);
 }else if(key==='branch'){
 state.branch=val;
 state.cfg=val+'_'+state.cfg.split('_')[1];
 if(expNo()&&state.workstep>walkthrough(expNo(),val).steps.length)state.workstep=0;
 if(expNo()===13||expNo()===14||expNo()===25)state.signal='';
 }else if(key==='cfg'){state.cfg=val;state.branch=val.split('_')[0]}
 else if(key==='cache')state.cfg=state.branch+'_kv'+val;
 else if(key==='tensor'){state.tensor=val;state.group=0;state.row=0}
 else if(['module','workstep','width','question','l','wait','rtlLayer','row','group','head','lane','position','plane'].includes(key))state[key]=Number(val);
 else state[key]=val;
 },key==='lang');
 if(route[0]==='explorer'&&['xjump','xlook','xparam'].includes(key))window.scrollTo(0,0);
 if(locationInLesson>=0)window.scrollBy(0,$$(sections)[locationInLesson].getBoundingClientRect().top-top);
 if(['kind','art','lang'].includes(key))revealArticle();
}
function modal(h,body,search=false){
 const dlg=$('#dialog');
 dlg.innerHTML=`<div class="dhead"><h3>${h}</h3>${ico('close','X',T('Close','關閉'))}</div><div class="dbody">${body}</div>`;
 dlg.showModal();dlg.scrollTop=0;
 if(search)$('#modal-find').focus();
}
function search(){
 modal(T('Search the handbook','搜尋手冊'),findBox('modal')+'<div class="index mini" id="matches">'+indexList('','all',true)+'</div>',true);
}
function toast(text){
 clearTimeout(toast.timer);$('#msg').textContent=text;$('#msg').classList.add('show');toast.timer=setTimeout(()=>$('#msg').classList.remove('show'),2400);
}
async function copy(text,message=T('Copied','已複製')){
 try{await navigator.clipboard.writeText(text);toast(message)}catch(err){
 const temp=document.createElement('textarea');temp.value=text;
 ($('#dialog').open?$('#dialog'):document.body).append(temp);
 temp.select();
 const ok=document.execCommand('copy');temp.remove();
 toast(ok?message:T('Select the text to copy it','請選取文字後複製'));
 }
}
function download(name,data,csv=false){
 const fmt=v=>'"'+String(v??'').replaceAll('"','""')+'"';
 const str=csv?'\ufeff'+[Object.keys(data[0]),...data.map(row=>Object.values(row))].map(r=>r.map(fmt).join(',')).join('\r\n'):JSON.stringify(data,null,2)+'\n';
 const a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob([str],{type:csv?'text/csv;charset=utf-8':'application/json'}));
 a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),3000);
}
function bin(j){
 const s=$('[data-bin]');if(!s)return;
 const v=Number(j);s.value=String(v);
 const name=$('.hidden-bins').options[v]?.text;
 $('.bin-read output').textContent=name;s.setAttribute('aria-valuetext',name);
 $$('.bins span').forEach((el,n)=>el.classList.toggle('hit',n===v));
}

document.addEventListener('click',ev=>{
 const link=ev.target.closest('a[href^="#"]');
 if(link){
  if(link.id==='skip'){ev.preventDefault();$('#main').focus();return}
  if(ev.ctrlKey||ev.metaKey)return;
  $('#dialog').close();showMenu(false);
  if(link.hash===location.hash){ev.preventDefault();window.scrollTo(0,0)}
  return;
 }
 if(ev.target===$('#backdrop'))showMenu(false);
 const el=ev.target.closest('button');
 if(!el)return;
 const {select,value,act,jump,step,branch,file}=el.dataset;
 if(jump){$('#'+jump)?.scrollIntoView({block:'start',behavior:matchMedia('(prefers-reduced-motion:reduce)').matches?'instant':'smooth'});return}
 if(select){change(select,value);return}
 const i=expNo();
 switch(act){
 case 'nextstep':case 'prevstep':change('workstep',state.workstep+(act==='nextstep'?1:-1));break;
 case 'continue-step':
   change('workstep',state.workstep+1);
   $('.workControls').scrollIntoView({block:'start'});
   $('.workControls [aria-pressed=true]').focus({preventScroll:true});
   break;
 case 'paired':{
   refresh(()=>{
     if(i===28){state.art=value;state.kind=D.roster[value].dataset}
     else {state.width=10;state.question=state.branch==='static'?12:13}
   });
   if(i===28)revealArticle();
   const target=i===28?$('#answers') : $('.question');
   target.setAttribute('tabindex','-1');target.focus({preventScroll:true});
   target.scrollIntoView({block:'start'});break;
 }
 case 'menu':showMenu(!document.body.classList.contains('menu-open'));break;
 case 'close':$('#dialog').close();break;
 case 'search':search();break;
 case 'link':{
   if(location.protocol==='file:')copy(currentHash(true),T('Reference copied · paste in handbook search','已複製定位碼，可貼入手冊搜尋欄'));
   else copy(new URL(currentHash(true),location.href).href);
   break;}
 case 'plate':{
   const file=zh?'workflow-zh-TW.svg':'workflow-en.svg';
   const url=window.runqImages?.[file]||file;
   modal(T('Research sequence','研究流程'),`<a class="secondary" href="${url}" download="${file}">${icon('Download',15)} SVG</a><div class="scroll"><img class="fullplate" src="${url}" alt="${T('The 28 design steps','28 項實驗的設計流程')}"></div>`);break;}
 case 'copy':copy(el.parentNode.querySelector('pre').textContent);break;
 case 'source':{
  const x=D.lessons[Number(step)-1],s=x.sources[editionFor(branch)];
  modal(e(x.symbol),`<p>${mono(s.path+':'+s.line)}</p><p>${e(pair(x.hardware))}</p>
  ${[15,17,21].includes(x.step)?`<p>${T('Both residuals use the 40-bit path (R22 mask 3). The early fallback is not active.','兩處殘差都使用 40 位元路徑（R22 遮罩 3），不走早期備用分支。')}</p>`:''}
  <div class="links">${fileLink(s.path,s.line,T('Open the complete C file','閱讀完整程式'))}${anchor('code/'+editionFor(branch)+'/'+moduleFor(x,branch),T('C walkthrough','查看模組導讀'))}</div>${codeBox(s.code,'source')}`);break;}
 case 'rtl-source':modal(e(file),codeBox(D.rtl[file],'source'));break;
 case 'more':case 'less':{
  const a=selectedSeries(i).series, idx=a.findIndex(r=>r.l===state.l);
  change('l',a[idx+(act==='more'?1:-1)].l);break;}
 case 'nextq':case 'prevq':change('question',state.question+(act==='nextq'?1:-1));break;
 case 'save-required':download('required.json',D.banks);break;
 case 'save-contract':download('contract.json',D.contracts);break;
 case 'save-config':download(state.cfg+'.json',D.parameters[state.cfg]);break;
 case 'save-map':download(state.cfg+'-layers.csv',D.layers.filter(r=>r.configuration===state.cfg),true);break;
 case 'save-series':{
  const {series}=selectedSeries(i);
  download(id(i)+'-'+(series[0].b||'shared')+'-profile.csv',series.map(r=>({step:i,branch:r.b||'shared',axis:i===24?'reciprocal_bits':[16,25].includes(i)?'validation_text':i===26?'fraction_bits':'layer',index:r.l,signal:r.s,count:r.n,...r.v})),true);break;}
 }
});
document.addEventListener('change',ev=>{
 const el=ev.target;
 if(el.dataset.field){
 if(el.type==='number')el.value=String(Math.min(+el.max,Math.max(+el.min,Math.trunc(Number(el.value))||0)));
 change(el.dataset.field,el.value);
 }
});
document.addEventListener('input',ev=>{
 const el=ev.target;
 if(el.id==='index-find')$('#entries').innerHTML=indexList(el.value,state.phase);
 if(el.id==='modal-find')$('#matches').innerHTML=indexList(el.value,'all',true);
 if(el.matches('[data-bin]'))bin(el.value);
});
document.addEventListener('pointerover',ev=>{const el=ev.target.closest('.bins [data-j]');if(el)bin(el.dataset.j)});
document.addEventListener('keydown',ev=>{
 if(ev.key==='Escape')showMenu(false);
 if((ev.metaKey||ev.ctrlKey)&&ev.key.toLowerCase()==='k'){ev.preventDefault();search()}
 if(ev.key==='Enter'&&ev.target.id==='modal-find')$('#matches a')?.click();
});
$('#dialog').addEventListener('click',ev=>{if(ev.target===$('#dialog'))$('#dialog').close()});
window.addEventListener('hashchange',go);
window.addEventListener('resize',()=>{if(!matchMedia('(max-width: 960px)').matches)showMenu(false);else $('#side').inert=!document.body.classList.contains('menu-open')});
go();
