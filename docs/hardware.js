'use strict';
const over28=()=>Array.from({length:28},(_,j)=>j);
function fieldsMap(r,groups){
 return groups.map(([head,links,rows])=>`<section class="param-group">
 <div class="sectionline"><h3>${head}</h3><span>${links.map(i=>anchor(id(i)+(i>=13?'/'+state.branch:''),id(i).toUpperCase())).join(' · ')}</span></div>
 <dl class="values">${rows.map(([name,desc,value])=>`<div><dt>${desc}<small>${name}</small></dt><dd>${mono(value??(r[name]||T('Bypassed','不經此路徑')))}</dd></div>`).join('')}</dl></section>`).join('');
}
function layerData(key,l){
 const b=key.split('_')[0],isStatic=b==='static';
 const r=D.layers.find(v=>v.configuration===key&&Number(v.layer)===l);
 const c=D.parameters[key], env=c.environment;
 const tail=D.layers.find(v=>v.configuration===key&&Number(v.layer)===27);
 const path=b==='static'?'static':'direct24';
 const unit=(v,f)=>v+' × 2^('+(Number(f)>0?'−'+f:String(-Number(f)))+')';
 const coefficient=(k,label)=>[k,label,unit(r[k],r[k.replace('_scale_inverse','_inverse').replace('_code','_f')])];
 const groups=[
 [T('Projection inputs','投影輸入'),[4,5,6],[
 ['projection_weights',T('Weight storage','權重儲存')],['weight_group',T('Products per group','每組乘積數')],
 ['QKV_input_scale',T('Q / K / V input scale','Q、K、V 輸入尺度')],
 coefficient('QKV_scale_inverse_code',T('Q / K / V reciprocal','Q、K、V 尺度倒數')),['QKV_inverse_width',T('Reciprocal width','倒數位寬')],
 ['W1_W3_input_scale',T('W1 / W3 input scale','W1、W3 輸入尺度')],
 coefficient('W1_W3_scale_inverse_code',T('W1 / W3 reciprocal','W1、W3 尺度倒數')),['W1_W3_inverse_width',T('Reciprocal width','倒數位寬')]]],
 [T('Cache and attention','快取與注意力'),[8,10,12,24,27],[
 ['Q_before_RoPE',T('Q before rotation','旋轉前 Q')],['K_before_RoPE',T('K before rotation','旋轉前 K')],
 ['cache_bits',T('Bits per K or V','K 或 V 的儲存位寬')],['K_scale',T('K step','K 間距')],coefficient('K_write_inverse_code',T('K write reciprocal','K 寫入倒數')),
 ['V_scale',T('V step','V 間距')],coefficient('V_write_inverse_code',T('V write reciprocal','V 寫入倒數')),
 ['Q_at_dot',T('Q at dot product','點積使用的 Q')],['score',T('Score format','分數格式')],coefficient('score_factor_code',T('Score factor','分數係數')),
 coefficient('V_factor_code',T('V factor','V 係數')),['weighted_V',T('Weighted V','V 加權和')]]],
 [T('Wo and residuals','Wo 與殘差'),[13,14,22],[
 ['Wo_input',T('Wo input format','Wo 輸入格式')],['Wo_input_scale',T('Input scale','輸入尺度')],
 ['Wo_inverse_code',T('Input reciprocal','尺度倒數'),isStatic?unit(r.Wo_inverse_code,r.Wo_inverse_f):T('Bypassed','略過編碼')],
 ['Wo · group',T('Group coefficient','組和縮放係數'),isStatic?'U0.32':'U0.24'],['residual1',T('First sum','第一次相加')],['residual2',T('Second sum','第二次相加')]]],
 [T('Feed-forward network','前饋網路'),[18,19,20],[
 ['W1_out',T('W1 output','W1 輸出')],['W3_out',T('W3 output','W3 輸出')],['SiLU',T('Table samples','表值'),'Q5.26'],
 ['RUNQ_S19_MODE',T('Gate mode','閘控模式'),env.RUNQ_S19_MODE],['W2_out',T('W2 output','W2 輸出')],['RUNQ_W20_MODE',T('W2 mode','W2 模式'),env.RUNQ_W20_MODE]]],
 [T('Once after layer 27','僅在第 27 層後執行'),[25,26],[
 ['final_RMSNorm_input',T('Final RMSNorm input','最終正規化輸入'),tail.final_RMSNorm_input],['classifier_input',T('Classifier input','分類器輸入'),tail.classifier_input],
 ['RUNQ_C26_BITS',T('Classifier coefficient fraction','分類器係數小數位'),env.RUNQ_C26_BITS]]]
 ];
 return {key,l,b,r,c,isStatic,path,env,groups};
}
function comparedFields(key,l,mode){
 const [branch,kv]=key.split('_');
 const keys=mode==='cache'?[branch+'_kv8',branch+'_kv10']:['static_'+kv,'direct24_'+kv];
 const values=keys.map(id=>{
  const {r,groups}=layerData(id,l);
  return groups.flatMap(([part,links,attrs])=>attrs.map(([k,desc,value])=>({final:links.includes(25),k,desc,value:value??(r[k]||T('Bypassed','略過'))})));
 });
 const rows=[],tail=[];
 values[0].forEach(({k,final,desc,value},j)=>{
   const alt=values[1][j].value;
   if(value===alt)return;
   (final?tail:rows).push([desc+'<small>'+e(k)+'</small>',mono(value),mono(alt)]);
 });
 const table=arr=>tab([T('Parameter','參數'),...keys.map(cfgName)],arr,'wrap diffTable');
 return `<section class="differencePanel"><h3>${T('Changes at layer ','第 ')+l+T('',' 層的參數差異')}</h3>
 <p>${mode==='cache'?T('Both columns use the same Wo input. The K and V grids change with the cache width, so the write reciprocals and the downstream factors must be read together.','左右兩欄使用相同的 Wo 輸入方式。快取位寬改變後，K、V 刻度、寫入倒數及後續使用的係數須一起看。'):T('Both columns use the same cache width. Static int8 encodes the input once more. The direct path keeps the 24-bit code and its fraction. Later formats were chosen separately for each branch.','兩欄的快取位寬相同。靜態分支多做一次編碼，直接分支保留 24 位元編碼及其小數位，後續格式則分支選定。')}</p>
 ${table(rows)}
 ${tail.length?`<h3>${T('Once after layer 27','僅在第 27 層後執行')}</h3>${table(tail)}`:''}
 <p class="minor">${T('Only differing entries from the parameter map are shown. The JSON and CSV files above belong to the selected configuration.','表中只列出兩個配置不同的欄位。上方的 JSON 和 CSV 屬於目前選取的單一配置。')}</p></section>`;
}
function config(){
 const {key,l,b,r,c,isStatic,path,env,groups}=layerData(state.cfg,Number(state.l));
 const diff=state.compare||'full';
 return `<article class="config ${!isStatic?'direct':''}">${title(T('Implementation · 04 paths','實作 · 4 個配置'),T('Four configurations','4 個最終配置'),T('Choose the input to Wo and the number of bits per cached element. The layer map follows the bound files for that combination.','選擇 Wo 的輸入方式及每個快取元素的位寬。逐層參數表會切換到那個組合實際綁定的檔案。'))}
 <div class="configSelect"><div class="fields">
 <div class="control"><span>Wo</span>${branchTabs(b)}</div>
 <div class="control"><span>${T('Cache','快取')}</span>${tabs('KV','cache',Number(r.cache_bits),[[8,'KV8'],[10,'KV10']])}</div>
 ${opt(T('Layer','層號'),'l',l,over28())}</div>
 <div class="filebar"><strong>${mono(key)}</strong><div>${btn('save-config',icon('Download',15)+' JSON','quiet')}${btn('save-map',icon('Download',15)+T('28 layers · CSV','28 層 · CSV'),'quiet')}</div></div></div>
 <div class="guideLinks">${arrow("explorer/"+key+"/"+l+"?view=tables",T("Inspect values","查看量化數值"))}${arrow("code/"+key+"/8",T("Follow this version in C","查看此版的 C 導讀"))}${anchor("access",T("Get model files","取得模型檔案"))}${fileLink("decoder/configs/"+key+".json",0,T("Configuration file","配置檔"))}</div>
 <p>${isStatic?T('The encoder converts weighted V to int8. The group coefficient combines the Wo input scale and the weight scale.','編碼器將 V 加權和轉成 int8。組和係數合併 Wo 輸入尺度與權重尺度。'):T('The input bypasses the int8 encoder. Its fractional bits stay with the weighted-V code, so the group coefficient represents the weight scale alone.','輸入繞過 int8 編碼器。V 加權和的編碼保留原有小數位，因此組和係數只需表示權重尺度。')}</p>
 <div class="diffMode">${tabs(T('Parameter comparison','參數對照'),'compare',diff,[['full',T('Layer map','逐層參數')],['cache',T('KV8 vs KV10','快取差異')],['branch',T('Wo branches','分支差異')]])}</div>
 ${diff==='full'?fieldsMap(r,groups):comparedFields(key,l,diff)}
 <details><summary>${T('RMSNorm · both sites at this layer','這一層兩個 RMSNorm 的格式')}</summary>${rmsTable(l,'att')}${rmsTable(l,'ffn')}</details>
 <details><summary>${T('Bound parameter files','綁定的參數檔')}</summary>
 <p>${T('The JSON binds tables by branch and cache width. A loaded table is not always used: the direct Wo path bypasses input recoding.','JSON 依分支和快取位寬綁定表格。載入不代表實際參與運算，例如直接 Wo 路徑略過輸入重編碼。')}</p>
 ${tab([T('Binding','參數'),T('File','檔案'),T('Source','來源')],Object.entries({...c.arguments,...env}).filter(([,v])=>v.startsWith('decoder/')||v.startsWith('model/')).map(([k,v])=>[mono(k),mono(v),v in D.banks?anchor('access',T('Model package','模型下載')):fileLink(v,0,T('Repository','專案內'))]),'wrap')}</details>
 <h2>${T('Trace this configuration','追蹤這個配置')}</h2>
 ${sourceBox(14,path)}${sourceBox(25,path)}
 ${codeBox('python3 runq.py demo --config '+key+' --name '+key+'-demo')}
 ${arrow('rtl/row/'+l+'/0/'+key,T('Map this layer to hardware','查看這一層的硬體對應'))}
 ${footer(['e28',ename(28)],['rtl',navList()[3][2]])}</article>`;
}

const srcRTL=name=>btn('rtl-source',icon('CodeXml',15)+name,'quiet',`data-file="${name}"`);
const entries=()=>Object.entries(D.layout.entries).filter(([,v])=>v.group===64);
const numInput=(name,label,v,max)=>`<label class="control"><span>${label}</span><input type="number" value="${v}" min="0" max="${max}" data-field="${name}"></label>`;
const layoutOf=t=>D.layout.entries[t==='classifier'?'token':t];
function rowMemory(){
 const t=state.tensor,cfg=state.cfg,p=layoutOf(t),l=p.layers===1?0:state.rtlLayer,r=state.row,g=state.group,n=p.columns,
 groups=n/64,base=p.offset+l*p.layer_stride+r*n,scale=p.scale_offset+l*p.layer_stride+4*r*groups,
 isEmbed=t==='token',isWq=t==='Wq',input=cfg.startsWith('static'),cf=isEmbed?40:t==='classifier'||t==='Wo'&&!input?24:32;
 const sWord=n/4+(isEmbed?2:1)*g;
 const annotate=t==='Wo'?T('Read the selected branch file. Skip its 8-byte header. Each 16-byte record is [direct, static]; use the matching field, not the historical format name.','使用所選分支自己的檔案。略過 8 位元組標頭後，每筆 16 位元組依序為直接、靜態兩欄。要同時選對檔案與欄位。'):t==='W2'?T('Mode 7 selects coefficient plane 2 and output grid 1 after the 4-byte header. One row has 128 groups.','4 位元組標頭後，模式 7 使用係數平面 2 與輸出刻度 1。每列有 128 組。'):t==='classifier'?T('The classifier shares token weights but reads its own coefficients from plane 1 after the 16-byte header.','分類器與詞元嵌入共用權重，係數則讀取獨立檔案中 16 位元組標頭後的第 1 號平面。'):isEmbed?T('The embedding coefficients use 64-bit containers with 40 fractional bits after a 16-byte header. A coefficient consumes two local 32-bit words.','嵌入係數存於 16 位元組標頭後，採 64 位元容器與 40 個小數位。每筆占兩個 32 位元的本地記憶體字。'):T('The host combines each binary32 weight scale with the corresponding binary32 input scale in double precision. Multiply by 2³², round positive halves up and reject values outside unsigned 32-bit range.','主機以雙精度乘上各組的單精度權重尺度與對應輸入尺度。再乘以 2³²，正數在半格時向上取整，超出無號 32 位元範圍就不能載入。');
 return `<section class="topic"><h2>${T('Locate a weight group','找到一組權重')}</h2>
 <p>${T('All indices are zero-based. The checkpoint begins with a 256-byte header. Within a matrix layer the signed weight bytes come first, followed by one stored float scale per group of 64.','索引從 0 開始。權重檔以 256 位元組的標頭起始。每層矩陣先排列有號權重，接著每 64 個權重存一個浮點尺度。')}</p>
 <div class="instrument">
 <div class="fields">${opt(T('Tensor','矩陣'),'tensor',t,[...entries().map(([k])=>k),'classifier'])}${opt(T('Layer','層號'),'rtlLayer',l,p.layers===1?[0]:over28())}
 ${numInput('row',T('Row','列號'),r,p.rows-1)}${numInput('group',T('Group','組號'),g,groups-1)}</div>
 <div class="mapbody"><h4>${T('Checkpoint · byte offsets','權重檔 · 位元組偏移量')}</h4>
 <div class="maplabel"><span>${fmt(p.rows)} × ${fmt(n)} · int8</span><span>${fmt(groups)} ${T('scales / row','尺度 / 列')}</span></div>
 <div class="wordmap" aria-hidden="true"><div><i style="left:${g/groups*100}%;width:${100/groups}%"></i></div><div><i style="left:${g/groups*100}%;width:${100/groups}%"></i></div></div>
 <dl class="equations"><div><dt>${T('First weight byte','第一個權重位元組')}</dt><dd>${p.offset} + ${l} × ${p.layer_stride} + ${r} × ${n} + ${g} × 64 = <b>${fmt(base+g*64)}</b></dd></div>
 <div><dt>${T('Stored scale byte','原始尺度位元組')}</dt><dd>${p.scale_offset} + ${l} × ${p.layer_stride} + 4 × (${r} × ${groups} + ${g}) = <b>${fmt(scale+g*4)}</b></dd></div></dl>
 <h4>${T('Exported row · local 32-bit word indices','匯出的列映像 · 本地 32 位元字索引')}</h4>
 <div class="maplabel"><span>${T('Codes','權重')} · ${16*g}–${16*g+15}</span><span>${T('Coefficient','係數')} · ${sWord}${isEmbed?'–'+(sWord+1):''}</span></div>
 <div class="wordmap local"><div><i style="left:${g/groups*100}%;width:${100/groups}%"></i></div><div><i style="left:${g/groups*100}%;width:${100/groups}%"></i></div></div>
 <p class="minor">${T('Schematic, not to scale. The selected group spans 16 weight words. Coefficients start at word','示意圖不按容量比例繪製。每組占 16 個權重字。係數起始字索引為')} ${n/4} · F${cf}.</p>
 </div></div>
 <p>${annotate}</p>
 ${isWq?`<p>${T('The Wq example requests 816 words: 768 words of weights followed by 48 coefficient words. Supply four signed activation bytes per accepted beat. A group needs 16 accepted beats, not necessarily 16 cycles.','Wq 範例發出 816 個字的請求：768 個權重字之後接 48 個係數字。每次握手接收 4 個有號激活值，每組要接收 16 次，不一定在 16 個週期內完成。')} ${anchor('e07',T('Arithmetic example','算術範例'))}</p>${srcRTL('runq_wq_row.sv')}`:
 note(T('Layout only','此處只計算映像排列'),T('The provided row engine targets Wq. This tensor may require different operands, coefficients or dimensions.','現有列運算範例針對 Wq，其他矩陣可能需要不同的運算元、係數或維度。'))}
 ${codeBox(`python3 rtl/images.py row --config ${cfg} --tensor ${t} --layer ${l} --row ${r} --name row-${cfg}-${t}-${l}-${r}`)}
 <p class="minor">${T('Exports the entire row, not only the highlighted group. Each new export uses a fresh name under work/images/.','匯出的是整列，不只是標記的組。每一次匯出在 work/images/ 使用新名稱。')}</p></section>`;
}

function lookup(){
 return `<section class="topic"><h2>${T('Lookup banks','查找表記憶體')}</h2>
 <p>${T('A lookup table (LUT) stores constants at indexed addresses. On an FPGA, use a synchronous ROM or load block RAM through an explicit port. For an ASIC, map the same contract to a characterized memory macro.','查找表（LUT）按位址存放預先算好的常數。FPGA 可採同步 ROM，或由明確的寫入介面載入 block RAM；ASIC 則要將相同讀寫介面對應到具備時序模型的記憶體巨集。')}</p>
 ${tab([T('Image','映像'),T('Storage','儲存'),T('Consumer','使用方式')],[
 ['rsqrt.bin','256 × 32 · U1.23',T('8-bit address, low 24 bits valid. Restore the exponent outside the table.','8 位元位址，低 24 位有效。表外另行還原指數。')],
 ['rope.bin','8,192 × 64 × 2 · F30',T('Read signed cosine and sine for the same position and pair.','同一位置、同一配對的有號餘弦與正弦。')],
 ['exp.bin','50,177 × 32 · F30',T('Exponent samples for the shifted scores. Preserve the tail policy.','取分數平移後的指數表值，保留尾端處理規則。')],
 ['recip.bin','1,024 × 32',T('Use the reciprocal normalization in soft_reciprocal.','沿用 soft_reciprocal 的倒數正規化。')],
 ['silu.bin','32 · F26 · mode 2',T('Read both neighbors. Provide two ports or allocate successive reads before interpolation.','讀出相鄰兩筆後插值。需提供雙埠或安排兩次讀取。')]
 ],'wrap')}
 <h3>${T('An actual read at index 0','以位址 0 的讀取為例')}</h3>
 <ol class="steps"><li>${T('While normalization is idle, issue a load for the device-visible address of rsqrt.bin. The controller accepts 256 words. A failed load must not make the bank readable.','正規化閒置時，送出 rsqrt.bin 的裝置可見位址以啟動載入。控制器接收 256 個字，載入失敗時不得將表格標為可讀。')}</li>
 <li>${T('On an edge with index_valid and index_ready high, the bank samples address 0 and the caller’s tag. The stored result is 8,380,428, in units of 2⁻²³.','在 index_valid、index_ready 同時成立的時脈邊緣，記憶體取樣位址 0 和請求標記。此處表值為 8,380,428，單位是 2⁻²³。')}</li>
 <li>${T('Keep the response and tag stable until the consumer accepts them. A ROM lookup supplies only the stored term, not the full RMSNorm output.','回應與標記保持穩定，直到下游接收。ROM 只提供其中一個表值，不是整個 RMSNorm 的輸出。')}</li></ol>
 ${srcRTL('runq_rsqrt_table.sv')}${codeBox('python3 rtl/images.py luts --config '+state.cfg+' --name tables-'+state.cfg)}
 ${sourceBox(3,state.branch)}${sourceBox(11,state.branch)}${sourceBox(19,state.branch)}</section>`;
}
function kvPage(){
 const bits=state.cfg.endsWith('10')?10:8, pos=state.position, c=state.lane, head=state.head;
 const ix=32*(pos%16)+Math.floor(c/4),offset=((((state.rtlLayer*2+Number(state.plane))*8+head)*8192+pos)*128+c)*bits;
 return `<section class="topic"><h2>${T('A page of the KV cache','KV 快取的一頁')}</h2>
 <p>${T('One on-chip page holds 16 positions for one sequence, layer, key or value plane and KV head. Its owner keeps those tags. The backing layout shown here is a proposal for packed external memory, not the software heap layout.','一頁片上記憶體只保存同一序列、同一層、K 或 V 其中一種以及同一個 KV 頭的 16 個位置。外部管理器須保存這些標記。下方為建議的緊密排列，不是 C 程式的記憶體布局。')}</p>
 <div class="instrument"><div class="fields">${opt(T('Layer','層號'),'rtlLayer',state.rtlLayer,over28())}${opt(T('Plane','平面'),'plane',state.plane,[[0,'K'],[1,'V']])}
 ${opt(T('Head','KV 頭'),'head',head,over28().slice(0,8))}${numInput('position',T('Position','位置'),pos,8191)}${numInput('lane',T('Component','分量'),c,127)}</div>
 <div class="mapbody">
 <div class="equations"><div><dt>${T('Page / position','頁號 / 頁內位置')}</dt><dd>${Math.floor(pos/16)} / ${pos%16}</dd></div>
 <div><dt>${T('Local word / lane','本地字 / 通道')}</dt><dd>32 × ${pos%16} + ⌊${c}/4⌋ = <b>${ix}</b> · lane ${c%4}</dd></div>
 <div><dt>${T('External bit offset','片外位元偏移')}</dt><dd>((((${state.rtlLayer} × 2 + ${state.plane}) × 8 + ${head}) × 8,192 + ${pos}) × 128 + ${c}) × ${bits} = <b>${fmt(offset)}</b></dd></div></div>
 <div class="packed">${[0,1,2,3].map(k=>`<div class="${c%4===k?'active':''}">${k*bits}–${(k+1)*bits-1}</div>`).join('')}</div>
 <p class="minor">${T('Bit indices in one word. Four signed lanes × ','字內位元編號。4 個有號通道 × ')}${bits} = ${4*bits} bits. ${bits===10?T('Four packed 40-bit words fit five 32-bit transfers.','4 個 40 位元字緊密排列後占 5 次 32 位元傳輸。'):T('One word fits one 32-bit transfer.','每個字可用 1 次 32 位元傳輸。')}</p></div></div>
 <p>${T('A miss is a response, not valid data. Refill and retry. Before eviction, write dirty words back and wait for acknowledgement. Invalidate only while idle. A new question must never inherit a valid prefix.','未命中是回應狀態，不是有效資料。先補入，再重試。替換前須把修改過的字寫回並等待確認；只在閒置時作廢。新題目不可沿用上一題的有效前文。')}</p>
 ${srcRTL('runq_kv_page.sv')}${sourceBox(24,state.branch)}${sourceBox(27,state.branch)}</section>`;
}

function rtlFlow(){
 return `<figure class="transfer"><div class="stations">${[
 ['Files',T('Host export','主機匯出'),'row.bin · image.json'],['HardDrive',T('External memory','片外記憶體'),T('Mapped DDR bytes','DDR 映射位址')],
 ['Workflow',T('DMA adapter','DMA 轉接器'),'valid / ready'],['MemoryStick',T('On-chip bank','片上記憶體'),T('Sync. RAM / ROM','同步 RAM / ROM')],['Cpu',T('Compute','運算單元'),T('Codes & tags','編碼與標記')]
 ].map(([ic,h,d],j)=>`<div class="${j===2?'adapter':''}">${icon(ic,22)}<b>${h}</b><small>${d}</small></div>`).join(icon('ArrowRight',17))}</div>
 ${cap(T('Proposed load path.','建議載入路徑。'),T('The host supplies the bus address. The adapter and DDR controller are platform work. The page owner also needs a writeback path for modified KV data.','匯流排位址由主機提供。轉接器與 DDR 控制器仍須依平台實作，頁面管理器也需要寫回已修改的 KV 資料。'))}</figure>`;
}
function protocol(){
 const wait=Number(state.wait),periods=Array.from({length:wait+3},(_,i)=>i);
 const tracks=[
 ['rd_valid',j=>j===0?1:0],['rd_ready',j=>j===0||j>wait+1?1:0],['rd_index',j=>j===0?'768':'·'],
 ['rsp_valid',j=>j>=1&&j<=1+wait?1:0],['rsp_ready',j=>j>wait?1:0],['rsp_word',j=>j>=1&&j<=1+wait?'C₀':'·']
 ];
 return `<section class="topic"><h2>${T('Read timing and backpressure','讀取時序與下游停等')}</h2>
 <p>${T('For the Wq row, suppose a loaded bank accepts a read of word 768, the first coefficient. This diagram follows the interface rules. It is an illustration, not a captured waveform.','假設 Wq 的記憶體已完成載入，現在讀出第 768 個字，也就是第一個係數。以下是依介面規則繪製的示意，不是模擬波形。')}</p>
 <div class="instrument"><div class="fields">${opt(T('Response stalls (cycles)','回應停等週期'),'wait',wait,[0,1,2,3,4])}</div>
 <div class="timing scroll" tabindex="0"><div style="--count:${periods.length}">
 <strong>${T('Before edge','邊緣前')}</strong>${periods.map(j=>`<b>↑ ${j}</b>`).join('')}
 ${tracks.map(([name,f])=>`<code>${name}</code>${periods.map(j=>`<span class="${f(j)===1?'high':f(j)==='C₀'?'word':''}">${f(j)}</span>`).join('')}`).join('')}
 <strong>${T('Transfer','動作')}</strong>${periods.map(j=>`<b class="${j===0||j===wait+1?'taken':j<=wait?'waiting':''}">${j===0?T('Request','請求'):j===wait+1?T('Accept','接收'):j<=wait?T('Hold','保持'):T('Idle','閒置')}</b>`).join('')}</div></div>
 <p class="minor">${T('The request is sampled immediately before edge 0. The register changes after that edge. The response is first accepted at edge ','第 0 個邊緣前取樣請求。暫存器在邊緣之後才更新。回應實際在這個邊緣被接收：')}<b>${wait+1}</b> · rsp_valid &amp;&amp; rsp_ready.</p></div>
 <p>${T('One request can be outstanding. Hold the response stable during a stall. The tile cannot accept a replacement on the response edge. A synchronous active-low reset must be coordinated with the DMA peer.','一次只能有 1 筆未完成的請求。停等時回應保持穩定；回應被接收的同一個邊緣不能再接新請求。低有效同步重設須與 DMA 對端協調。')}</p>
 <h3>${T('Before the first read','第一次讀取之前')}</h3>
 <p>${T('Transfer a descriptor on cmd_valid && cmd_ready. Count only data_valid && data_ready beats. The last marker ends the whole descriptor, not an individual bus burst. A load error keeps the bank invalid. The adapter must handle ordering, timeouts and coordinated recovery.','以 cmd_valid && cmd_ready 接收描述子。只有 data_valid && data_ready 成立才算收到一筆。最後標記代表整份描述子結束，不代表個別匯流排突發傳輸結束。載入出錯時記憶體維持無效，排序、逾時與復原則由轉接器負責。')}</p>
 ${srcRTL('runq_tile.sv')}</section>`;
}
function rtlCatalog(){
 return `<section class="topic"><h2>${T('Operator map','運算與硬體對照')}</h2>
 <p>${T('Read the selected integrated C branch before choosing an RTL boundary. Model file conversion and diagnostic code are not arithmetic that a hardware operator must reproduce at runtime.','劃分 RTL 模組之前，先看實際選定的 C 分支。權重檔轉換、診斷紀錄不一定是推論電路每次需要執行的運算。')}</p>
 ${tab([T('Step','實驗'),T('Integrated C','整合後的 C 函式'),T('Implementation note','硬體注意事項')],D.lessons.slice(0,27).map(x=>[
 anchor(id(x.step)+(x.step>=13?'/'+state.branch:''),id(x.step).toUpperCase()),
 btn('source',e(x.symbol),'quiet mono',`data-step="${x.step}" data-branch="${state.branch}"`),e(pair(x.hardware))
 ]),'wrap operators')}</section>`;
}
function rtl(){
 const sections=[['row',T('Weight row','權重列')],['lut',T('Lookup tables','查找表')],['kv',T('KV page','快取頁')],['bus',T('Timing','讀取時序')],['ops',T('C operators','C 函式')]];
 const render={row:rowMemory,lut:lookup,kv:kvPage,bus:protocol,ops:rtlCatalog};
 return `<article>${title(T('Hardware · Design proposal','硬體 · 設計提案'),T('From C to RTL','從 C 到 RTL'),T('Trace an operand from its file, through a device-visible buffer and a real memory port, to the cycle in which hardware consumes it.','從檔案中的運算元出發，經過硬體可讀取的緩衝區和真實的記憶體介面，追到電路實際接收該筆資料的週期。'))}
 ${rtlFlow()}<div class="fields hw-options">${opt(T('Configuration','配置'),'cfg',state.cfg,options.map(c=>[c,cfgName(c)]))}${arrow('config/'+state.cfg+'/'+state.rtlLayer,T('Layer map','逐層參數'))}</div>
 <div class="tabnav">${sections.map(([k,v])=>`<button data-select="part" data-value="${k}" aria-pressed="${state.part===k}">${v}</button>`).join('')}</div>
 ${state.part==='row'?arrow('explorer/'+state.cfg+'/'+state.rtlLayer+'?tensor='+state.tensor+'&amp;row='+state.row+'&amp;group='+state.group,T('Inspect these 64 weights','查看這 64 個權重')):''}
 ${state.part==='lut'?arrow('explorer/'+state.cfg+'/'+state.rtlLayer+'?view=lut',T('Inspect lookup entries','查看查找表內容')):''}
 ${render[state.part]()}
 <h2>${T('Evidence for a hardware claim','硬體實作需要的證據')}</h2>
 ${note(T('Examples, not sign-off','範例不代表驗收完成'),T('The supplied SystemVerilog is a starting point. No integrated decoder, successful synthesis, timing closure or board result is claimed.','隨附 SystemVerilog 是實作起點。沒有宣稱已完成整機整合、合成、時序收斂或板端測試。'),'warn')}
 <ol class="steps"><li>${T('Obtain matching C input and output codes for the chosen format. Preserve signs, intermediate widths, rounding, saturation and tie handling. Do not hard-code an example result.','取得相同配置下的 C 輸入與輸出編碼。保留正負號、中間位寬、取整、截限與平手規則，不能把範例結果寫死。')}</li>
 <li>${T('A testbench may read files to drive the public pins. The design must not use file I/O, hierarchical preloads, simulator-only lookup initialization, real arithmetic or a DPI substitute. Exercise stalls, errors and reset.','測試平台可讀檔並經由公開接腳送資料。設計本體不可用檔案讀寫、階層灌值、僅模擬可用的表格初始值、實數運算或 DPI 代算。測試停等、錯誤與重設。')}</li>
 <li>${T('Inspect the mapped RAM or ROM cells, ports and enables on the actual target. A block-RAM attribute is only a request. Report simulation, mapped resources, constrained timing and board observations separately.','在實際目標平台檢查映射後的 RAM 或 ROM、埠與致能訊號。block RAM 屬性只是要求。功能模擬、資源映射、時序分析與板端結果必須分開交代。')}</li></ol>
 ${btn('save-contract',icon('Download')+' rtl/contract.json','secondary')}
 ${footer(['config',navList()[2][2]],['reproduce',navList()[4][2]])}</article>`;
}

function reproduce(){
 const section=(n,h,p,commands,after='')=>`<section class="topic"><h2><span class="count">${n}</span>${h}</h2><p>${p}</p>${codeBox(commands)}${after?`<p>${after}</p>`:''}</section>`;
 return `<article>${title(T('Methods · execution','方法 · 執行步驟'),T('Reproduction guide','重現指南'),T('Begin with the archived decisions. To generate new outputs, prepare the licensed files and start with one case. The handbook itself never starts a job.','先看保存的決策。要產生新的回答，再備妥授權檔案，先跑一個案例。手冊本身不會啟動任務。'))}
 ${section('01',T('Read a stored decision','閱讀已保存的決策'),T('Run commands at the repository root. Python 3.10+ is recommended. This optional command summarizes saved evidence for Wo without the model or a compiler.','在專案根目錄執行指令。建議 Python 3.10 以上版本。這個選用指令只彙整 Wo 的保存紀錄，不需要模型或編譯器。'),'python3 runq.py replay --step 14',T('Look for U0.32 on the static branch and U0.24 on the direct branch. The replay reads recorded statistics; it is not a fresh coefficient sweep.','靜態分支對應 U0.32，直接分支對應 U0.24。這裡讀取既有統計，不是重新搜尋係數。'))}
 ${section('02',T('Compile one C edition','單獨編譯一版 C'),T('Use a native Apple Silicon Mac (arm64), C11 Clang and PCRE 1 (pcre.h). x86 and Rosetta are not supported. Compiling needs no weights. Before generating answers, install the ','使用原生 Apple Silicon Mac（arm64）、C11 Clang 與 PCRE 1（pcre.h）。不支援 x86 或 Rosetta。編譯不需權重，執行推論前另行準備')+anchor('access',T('seven runtime files','7 份檔案'))+T('.','。'),
 'python3 runq.py build --config static_kv10\npython3 runq.py demo --config static_kv10 --name first-demo',T('The demonstration limits generation. It is not one of the recorded evaluation questions. New outputs stay in work/.','示範只生成少量詞元，不是研究的評分題目。新結果只寫到 work/。'))}
 ${section('03',T('Trace one step','追蹤一個實驗'),T('E13 branches at the input to Wo. Ask both paths the club question, then inspect a validation case at E14. These commands generate new outputs and require the model.','第 13 項在 Wo 入口分支。先用社團題觀察兩路，再看第 14 項的一份驗證輸入。這兩個指令都會使用模型並產生新結果。'),
 'python3 runq.py stages --step 13 --case 12 --name clubs\npython3 runq.py stages --step 14 --bank validation --case 1 --name wo14',
 T('The archived plans specify parent, kernel, table bindings and prompt bank. New responses receive no inherited human rating.','保存的執行規格列出前一版本、核心程式、數值表與輸入資料。新回答不會繼承舊評級。'))}
 ${section('04',T('Read a complete article','讀取完整文章'),T('Prepare both datasets first. The first command checks the token sequence only. The second runs the original and the four fixed paths on q002.','先準備兩個資料集。第一行只檢查詞元序列，第二行讓原版和 4 個固定點配置回答 q002。'),
 'python3 runq.py preflight --question q002 --config all\npython3 runq.py articles --question q002 --config all --threads 4 --name toy',
 T('Inspect work/runs/toy/q002/. A complete record needs the full prompt and a natural stop. Compare exact text and official metrics separately from a new human content review.','結果在 work/runs/toy/q002/。必須讀完全文並自然結束，才能標為完成。文字是否相同、官方分數與新一輪人工評讀分開判斷。'))}
 <details class="batch"><summary>${T('Full selected-path run · explicit opt-in','完整路徑 · 需自行啟動')}</summary>
 ${note(T('Long-running job','長時間運算'),T('This batch can take days and create large outputs. Review compute and disk budgets first. It is not required to read or use this guide.','整批可能耗時數天，並產生大量檔案。開始前先評估運算和磁碟空間。閱讀手冊不需執行。'),'warn')}
 ${codeBox('python3 runq.py pipeline --name research01 --threads 4 --confirm-batch')}
 <p>${T('The pipeline reads the archived decisions, then follows selected C paths for calibration, validation, short questions and articles. It neither re-optimizes formats nor runs every rejected candidate. Reuse a name only to resume an unchanged run. Do not delete an incomplete attempt.','流程先讀取保存的決策，再讓保留的 C 路徑依序處理校準、驗證、開發短題與長文。不會重新校準格式，也不會逐一重跑淘汰的候選。設定未改才可沿用名稱接續，保留中斷紀錄。')}</p></details>
 ${method().replace(arrow('reproduce',T('How to reproduce the selected paths','如何重現選定的路徑')),'')}
 ${footer(['rtl',navList()[3][2]],['access',navList()[5][2]])}</article>`;
}

function access(){
 return `<article class="assets">${title(T('Model files · v1.0.0','模型檔案 · v1.0.0'),T('Model & weights','模型與權重'),T('One Llama 3.2 3B Instruct Q8 export serves all four C editions. The handbook and source code work without downloading it.','4 個 C 版本使用同一份 Llama 3.2 3B Instruct Q8 權重。不下載模型也可以閱讀手冊與程式。'))}
 <div class="guideLinks">${ext(repoUrl+'/releases/tag/'+D.release.tag,'GitHub Releases')}${fileLink('notices/Llama-3.2-LICENSE.txt',0,T('Llama 3.2 license','Llama 3.2 授權'))}${fileLink('notices/Llama-3.2-USE_POLICY.md',0,T('Acceptable use policy','使用政策'))}${fileLink('Notice.txt',0,'Notice')}</div>
 <div class="guideLinks">${arrow("explorer",T("Browse the weights and parameters","瀏覽權重與量化參數"))}</div>
 <h2>${T('Install all seven files','安裝 7 份檔案')}</h2>
 <p>${T('Built with Llama. Read and accept the license and use policy before installing. In the extracted ','Built with Llama。請先閱讀並同意授權與使用政策。從解壓縮後的')}${ext(repoUrl,T('source tree','原始碼專案'))}${T(', run this command. It checks all three archives, joins the two weight parts in order and verifies each installed file. No model is run.','根目錄執行下列指令。程式會核對 3 個壓縮檔、依序合併兩段權重，再核對各安裝檔案。安裝不會啟動推論。')}</p>
 ${codeBox('python3 prepare.py release --accept-llama-license')}
 <p class="minor">${T('Reserve about 7 GiB while installing. Inference requires a native Apple Silicon Mac. Public GitHub downloads are not gated.','安裝期間請預留約 7 GiB，推論需原生 Apple Silicon Mac。GitHub 公開附件不設下載門檻。')}</p>
 <h2>${T('Offline installation','離線安裝')}</h2>
 <p>${T('Keep all three ZIPs in work/downloads/ with their original names. The two weight parts cannot be used independently.','將以下 3 份 ZIP 按原檔名放在 work/downloads/。兩個權重分卷不能單獨使用。')}</p>
 <div class="volumeList">${D.release.archives.map((a,i)=>`<a href="${e(D.release.base_url+a.name)}"><span>${pad(i+1)}</span><strong>${[T('Q8 weights · first half','Q8 權重 · 前半'),T('Q8 weights · second half','Q8 權重 · 後半'),T('Tokenizer and five coefficient files','分詞器和 5 份係數')][i]}<small>${e(a.name)}</small></strong><span>${(a.bytes/1048576).toFixed(1)} MiB</span>${icon('Download',17)}</a>`).join('')}</div>
 ${codeBox('python3 prepare.py release --accept-llama-license --from-dir "work/downloads"')}
 <div class="guideLinks">${ext(D.release.base_url+'SHA256SUMS',T('Archive checksums','壓縮檔校驗碼'))}${fileLink('ACCESS.md',0,T('Installation details','完整安裝說明'))}${anchor('code/static_kv10',T('Explore C editions','4 版 C 導讀'))}</div>
 <h2>${T('The seven runtime files','執行所需的 7 份檔案')}</h2>
 <p>${T('The tokenizer, embedding, W2 and classifier files are shared. Each Wo branch loads its own coefficient plane. The smaller per-layer formats, KV scales and lookup tables are in the ','所有版本共用分詞器、詞嵌入、W2 和分類器檔案。兩條 Wo 分支各有自己的係數表。逐層格式、快取尺度及查找表則放在')}${ext(repoUrl+'/tree/main/decoder/params',T('source repository','原始碼專案'))}${T('.','。')}</p>
 ${tab([T('Required path','必要路徑'),'MiB','SHA-256 · 12'],Object.entries(D.banks).map(([key,r])=>[mono(key),(r.bytes/1048576).toFixed(2),mono(r.sha256.slice(0,12))]),'wrap')}
 ${btn('save-required',icon('Download')+' required.json','secondary')}
 <details><summary>${T("Already have the original handover ZIP?","已有最初的交接包？")}</summary> <p>${T('If you already hold the authorized private handover, import only the listed inputs. Add --articles only when the archive and your permissions cover the benchmark data as well.','若已有授權的完整交接包，可只匯入上列檔案。只有在交接包和授權範圍都含長文資料時，才能加上 --articles。')}</p>
 ${codeBox('python3 prepare.py local "work/RunQ_Research_Handover.zip"')}</details>
 <h2>${T('Original article collections','長文資料來源')}</h2>
 <p>${T('Use QuALITY v1.0.1, English HTML-stripped development split, and LongBench v1, MultiFieldQA-en test split. Keep the original whitespace. The importer selects the archived IDs and checks the article and prompt fingerprints before writing local files.','使用 QuALITY v1.0.1 移除 HTML 標籤的英文開發集與 LongBench v1 的 MultiFieldQA-en 測試集。保留原始空格與換行。匯入工具會依原題號挑選資料，比對文章與提示文字的指紋後，才寫入本機。')}</p>
 ${codeBox('python3 prepare.py articles \\\\\\n  --quality "work/datasets/QuALITY.v1.0.1.htmlstripped.dev" \\\\\\n  --longbench "work/datasets/multifieldqa_en.jsonl"')}
 <div class="links">${ext('https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct','Meta · Llama 3.2 3B Instruct')}${ext('https://github.com/nyu-mll/quality','QuALITY · v1.0.1')}${ext('https://huggingface.co/datasets/zai-org/LongBench','LongBench · MultiFieldQA-en')}</div>
 ${note(T('Article rights','長文授權'),T('The release does not include article texts, reference answers or full long-form outputs. Obtain each dataset under its own terms before preparing study inputs.','發布包不含長文原文、參考答案與模型長文回答全文。準備長文題目前，請依各資料集規範取得原始資料。'))}
 <h2>${T('Source notices','來源與授權聲明')}</h2>
 ${Object.entries(D.notices).map(([file,body])=>`<details class="license"><summary>${e(file)}</summary><pre lang="en">${e(body)}</pre></details>`).join('')}
 ${footer(['reproduce',navList()[4][2]],['overview',navList()[0][2]])}</article>`;
}
