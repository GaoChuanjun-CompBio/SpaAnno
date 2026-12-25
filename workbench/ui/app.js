(()=>{
'use strict';
const $=id=>document.getElementById(id),main=$('main'),modal=$('modal'),offline=!!window.DEMO;
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const paths={
 work:'M3 3h7v8H3zM14 3h7v5h-7zM3 15h7v6H3zM14 12h7v9h-7z',
 time:'M3 5v5h5M3.3 10a9 9 0 1 1 .4 6M12 7v5l3 2',
 book:'M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14',
 globe:'M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M3 12h18M12 3q-8 9 0 18 8-9 0-18',
 upload:'M4 15v4a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-4M12 3v12M7 8l5-5 5 5',
 save:'M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3M12 3v12M7 10l5 5 5-5',
 run:'M6 3l14 9-14 9z',gear:'M3 7h3m5 0h10M3 17h10m5 0h3M11 7a2.5 2.5 0 1 1-5 0 2.5 2.5 0 0 1 5 0M18 17a2.5 2.5 0 1 1-5 0 2.5 2.5 0 0 1 5 0',
 reset:'M4 4v6h6M4 10a8.5 8.5 0 1 1 .6 6',
 spot:'M12 3l8.4 4.5v9L12 21l-8.4-4.5v-9zM12 9a3 3 0 1 1 0 6 3 3 0 1 1 0-6',
 cells:'M10 5a3 3 0 1 1-6 0 3 3 0 0 1 6 0M20 8a3.5 3.5 0 1 1-7 0 3.5 3.5 0 0 1 7 0M12 16a4.5 4.5 0 1 1-9 0 4.5 4.5 0 1 1 9 0M21 18a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0',
 dna:'M4 2c0 11 16 9 16 20M20 2C20 13 4 11 4 22M5 5h14M5 19h14M8 9h8M8 15h8',
 down:'M6 9l6 6 6-6',lock:'M5 10h14v11H5zM8 10V7a4 4 0 0 1 8 0v3M12 14v3',
 expand:'M3 9V3h6M15 3h6v6M21 15v6h-6M9 21H3v-6',plus:'M5 12h14M12 5v14',minus:'M5 12h14',
 fit:'M8 3H3v5M16 3h5v5M21 16v5h-5M8 21H3v-5M9 9h6v6H9z',close:'M5 5l14 14M5 19L19 5',
 ok:'M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M8 12l3 3 5-6', chip:'M5 5h14v14H5zM9 9h6v6H9zM9 5V2m6 3V2M5 9H2m3 6H2m17-6h3m-3 6h3M9 19v3m6-3v3',
 pic:'M3 4h18v16H3zM3 17l5-5 4 4 4-5 5 6M10 8a1.5 1.5 0 1 1-3 0 1.5 1.5 0 0 1 3 0',
 box:'M3 7l9-5 9 5v10l-9 5-9-5zM3 7l9 5 9-5M12 12v10M8 5l9 5',table:'M3 4h18v16H3zM3 9h18M3 14h18M10 9v11',
};
const I=k=>k?'<svg aria-hidden="true" viewBox="0 0 24 24"><path d="'+paths[k]+'"/></svg>':'';
const btn=(a,s,i='',cls='btn',extra='')=>'<button type="button" data-a="'+a+'" class="'+cls+'" '+extra+'>'+I(i)+s+'</button>';
const icon=(a,i,s)=>btn(a,'',i,'icon','aria-label="'+esc(s)+'" title="'+esc(s)+'"');
let en=false,token='',page='work',job=null,r,report,chosen,section,sections,indices,layer,col,dominant,means,filter,pal,loc,renderId=0,stageId=0,watch,hide,scale,zoom=1,dx=0,dy=0,ro,paint,gen=0;
if(!offline){
  token=location.hash.slice(1)||sessionStorage.getItem('spaanno')||'';
  if(token){sessionStorage.setItem('spaanno',token);history.replaceState(null,'',location.pathname)}
}
const t=(c,e)=>en?e:c,fmt=n=>Number(n).toLocaleString('en-US'),pct=x=>(x*100).toFixed(1)+'%',num=x=>x==null?'—':Number(x.toPrecision(4)).toString();
const sampleName=k=>k==='transfer'?t('标注切片示例','Labeled sections'):t('大脑皮层切片','Cerebral cortex');
const title=()=>job?job.title:sampleName(preset), isAnn=()=>r.task==='annotate', demo=()=>!job||job.demo;
const snapshot=()=>job?.can_view&&job.stage!=='done';
const skippedCount=rows=>(rows||[]).filter(v=>v.status!=='ok').length;
const outcome=j=>j.stage==='done'&&skippedCount(j.partial)?t('已完成，'+skippedCount(j.partial)+' 项未通过','Done, '+skippedCount(j.partial)+' controls failed'):stateName(j.stage);
const taskName=k=>k==='annotate'?t('细胞类型注释','Cell-type annotation'):k==='whole'?t('整基因预测','Whole-gene prediction'):t('局部表达恢复','Local recovery');
const taskKey=x=>x.mode==='projection'?'whole':x.task;
const defaults=()=>({task:'annotate',mode:'reference',device:'auto',genes:demo()?'CUX2 RORB BCL11B FOXP2 PLP1 GFAP MBP':'',controls:[],nnls_protocol:'imaging',calibration:'auto',expected_cells:demo()?17:30,grid_width:100,label_key:'cell_type',section_key:'section',donor_key:'donor',cells_key:'n_cells',xy_key:'spatial',reference_layer:'auto',query_layer:'auto'});
let historyWatch,catalogReady,bgTimer,bgId;let c=defaults(),catalog=[],comparison=null,preset='annotate';
const group=()=>({reference:'annotate',transfer:'transfer',counts:'local',percell:'local',projection:'whole'}[c.mode]);
const methodName=id=>catalog.find(d=>d.id===id)?.name||id;
function notify(msg){clearTimeout(hide);$('toast').textContent=msg;hide=setTimeout(()=>$('toast').textContent='',3800)}
function dialog(title,html){clearTimeout(watch);stageId++;modal.className='';modal.innerHTML='<div class="innerline"><h2>'+esc(title)+'</h2>'+icon('close','close',t('关闭','Close'))+'</div>'+html;if(!modal.open)modal.showModal();modal.scrollTop=0}
function fail(e){dialog(t('未能完成操作','Could not finish'),'<p class="warn">'+esc(e.message||e)+'</p><div class="end">'+btn('close',t('返回','Back'))+'</div>')}
async function request(path,data,blob=false){
 let opts={headers:{'X-SpaAnno':token}};
 if(data instanceof File){opts.method='PUT';opts.body=data}
 else if(data){opts.method='POST';opts.body=JSON.stringify(data);opts.headers['Content-Type']='application/json'}
 const res=await fetch(path,opts);
 if(!res.ok)throw Error((await res.json()).error||res.statusText);
 return blob?res.blob():res.json()
}
function act(p){Promise.resolve(p).catch(fail)}
function top(){
 $('status').textContent=offline?t('交互预览','Interactive preview'):t('本地运行','Local session');
 $('lang').innerHTML=I('globe')+t('EN','中文');document.documentElement.lang=t('zh-CN','en');
 $('nav').innerHTML=[['work',t('分析工作台','Workspace')],...(offline?[]:[['refine',t('校正预测图','Refine maps')]]),['time',t('运行记录','History')],['book',t('使用指南','Guide')]].map(([name,title])=>btn(name,title,name==='refine'?'dna':name,page===name?'active':'')).join('');
}
const select=(id,pairs,val)=>'<select id="'+id+'" aria-label="'+esc(id)+'">'+pairs.map(([k,s])=>'<option value="'+esc(k)+'" '+(String(k)===String(val)?'selected':'')+'>'+esc(s)+'</option>').join('')+'</select>';
const field=(id,name,el)=>'<div class="settingbox"><label for="'+id+'">'+esc(name)+'</label>'+el+'</div>';
const option=(id,name,pairs)=>field(id,name,select(id,pairs,c[id]));
const textField=(id,name,v=c[id],typ='text')=>field(id,name,'<input id="'+id+'" value="'+esc(v)+'" type="'+typ+'">');
const modeOptions=()=>c.task==='annotate'?[['reference',t('仅用参考细胞标签','Cell labels only')],['transfer',t('加用已标注的空间切片','With labeled sections')]]:[['counts',t('总计数与每点细胞数','Counts + cells per spot')],['percell',t('每细胞均值','Per-cell means')],['projection',t('参考投影','Projection')]];
function settings(){
 let a=c.task==='annotate',tr=c.mode==='transfer';
 const tab=(name,i,sub)=>btn('task:'+name,'<span class="micon">'+I(i)+'</span><span><strong>'+taskName(name)+'</strong><small>'+sub+'</small></span><i></i>','','mode '+(taskKey(c)===name?'active':''),'aria-pressed="'+(taskKey(c)===name)+'"');
 $('settings').innerHTML='<div class="innerline"><h2>'+I('gear')+t('分析设置','Analysis settings')+'</h2>'+icon('reset','reset',t('重置参数','Reset settings'))+'</div><div class="settingbox tasks"><label>'+t('分析任务','Task')+'</label>'+
 tab('annotate','cells',t('估计各点位的细胞比例','Estimate fractions per spot'))+tab('enhance','spot',t('恢复已测基因的局部信号','Restore measured signals'))+tab('whole','dna',t('推断整片未测的基因','Estimate unmeasured genes'))+'</div>'+
 (c.mode==='projection'?'':option('mode',a?t('参考信息','Reference'):t('表达矩阵单位','Expression input'),modeOptions().filter(v=>v[0]!=='projection')))+
 (a?'':field('genes',t('目标基因','Target genes'),'<textarea id="genes" placeholder="CUX2, RORB, ...">'+esc(c.genes)+'</textarea>'))+
 '<div class="settingbox"><label>'+t('分析方法','Methods')+'</label>'+btn('choose','<strong>SpaAnno</strong><span>'+ (c.controls.length?t(' + '+c.controls.length+' 项对照',' + '+c.controls.length+' controls'):offline?t('查看对照','Controls'):t('添加对照','Add controls'))+'</span>'+I('down'),'','picker')+'</div>'+
 '<div class="devices">'+option('device',t('计算设备','Device'),[['auto',t('自动选择','Automatic')],['cpu','CPU'],['cuda','CUDA'],['directml','DirectML']])+
 btn('advanced',t('高级参数','Advanced')+I('gear'),'','advanced','aria-haspopup="dialog"')+'</div><div class="runzone">'+
 btn('run',(offline?t('如何运行分析','Run locally'):t('运行分析','Run analysis')),'run','btn primary')+'<div class="info">'+I('lock')+t('数据仅在本机处理','Data stay on this computer')+'</div></div>';
}
const fieldKeys=()=>[['label_key','细胞类型','Cell type'],['xy_key','坐标','Coordinates'],['section_key','切片编号','Section'],['donor_key','训练供体','Training donor'],['cells_key','每点细胞数','Cells per spot'],['reference_layer','参考表达层','Reference layer'],['query_layer','空间表达层','Spatial layer']].filter(([key])=>(key!=='donor_key'||c.mode==='transfer')&&(key!=='cells_key'||c.mode==='counts'));
function advanced(){
 const mode=c.mode;
 const texts={
   reference:t('可按参考频率或表达谱校准比例。提供坐标时，SpaAnno 会在同一切片内检查是否需要平滑。','Select a calibration strategy. With coordinates SpaAnno can apply gated smoothing within each section.'),
   transfer:t('网格宽度与训练切片坐标使用同一单位。只提供训练供体的标注，目标切片不需要标签。','Use the same units as the training coordinates. Only training donors need labels.'),
   projection:t('所有目标基因都从拟合面板中移除。整基因预测只用参考投影，无需每点细胞数。','All targets are held out. Projection does not require cell counts per spot.'),
   counts:t('每点总计数会除以细胞数。已测基因按点位分折恢复，未测基因只输出投影。','Counts are divided by cells per spot. Measured targets use held-out spots. Unmeasured targets use projection only.'),
   percell:t('空间矩阵应为每细胞均值，无需再除以细胞数。请勿输入已取对数的数据。','Supply per-cell means. Do not divide twice or use log-transformed data.')
 };
 dialog(t('高级参数','Advanced settings'),'<span class="badge">'+groupName(group())+'</span><p class="explain">'+texts[mode]+'</p>'+
 (mode==='transfer'?textField('grid_width',t('网格宽度（坐标单位）','Grid width in coordinate units'),c.grid_width,'number'):mode==='reference'?option('calibration',t('比例校准','Calibration'),[['auto',t('自动','Automatic')],['frequency',t('按参考频率','Reference frequency')],['expression',t('按表达谱','Expression')]]):'')+
 '<div class="grid">'+fieldKeys().map(([key,cn,us])=>textField(key,t(cn,us))).join('')+'</div>'+
 '<p class="note">'+t('表达层设为 auto 时优先读取 counts，其次读取 X。随机种子固定为 42。设备选择只作用于 SpaAnno。','Auto reads counts first, then X. Fixed seed 42. Device selection applies to SpaAnno only.')+'</p>'+
 '<div id="advErr"></div><div class="end">'+btn('close',t('取消','Cancel'))+btn('applyAdvanced',t('应用设置','Apply'),'ok','btn primary')+'</div>');
 modal.className='advancedModal';
}
async function loadResult(j=null,task='annotate'){
 const draw=++gen,base=j?'/job/'+j.id+'/':'/demo/'+task+'/';
 const [v,q]=offline?[DEMO[task].result,DEMO[task].report]:await Promise.all([request(base+'result.json'),request(base+'report.json')]);
 const interim=j?.can_view&&j.stage!=='done';
 const comp=interim?(j.partial?.length?await request(base+'snapshot'):null):j&&!j.has_compare?null:offline?DEMO[task].compare:await request(base+'compare.json');
 if(draw!==gen)return;
 comparison=comp;preset=j?(v.mode==='transfer'?'transfer':taskKey(v)):task;
 job=j;r=v;report=q;c={...defaults(),...(j?.config||{}),task:r.task,mode:r.mode,genes:j?j.config.genes.join(' '):task==='whole'?r.names.join(' '):defaults().genes};
 if(!j&&task==='transfer'){c.grid_width=4;c.genes=''}
 if(j&&r.task==='annotate'&&j.demo)c.genes=c.mode==='transfer'?'':defaults().genes;
 sections=[...new Set(r.sections)];section=sections[0];col=0;layer=isAnn()?'dominant':(r.raw?'values':'projection');
 dominant=isAnn()?r.values.map(row=>row.reduce((m,v,i)=>v>row[m]?i:m,0)):[];
 pal=r.names.map((n,i)=>({'L2/3 IT':'#396cdb','L4 IT':'#16aca3','L5 IT':'#efa72c','L6 CT':'#ee7154','Oligodendrocyte':'#8b6bce','Astrocyte':'#d678a6'}[n]||['#396cdb','#16aca3','#efa72c','#ee7154','#8b6bce','#d678a6','#5aa052','#694d48','#6da5da','#bd8f45'][i]||'hsl('+((123+i*137.5)%360)+',57%,47%)'));
 resetSection();page='work';show();
}
function resetSection(){
 indices=r.ids.map((_,i)=>i).filter(i=>r.sections[i]===section);
 means=r.names.map((_,k)=>indices.reduce((s,i)=>s+r.values[i][k],0)/indices.length);
 filter=-1;zoom=1;dx=dy=0;chosen=indices[0];
 if(r.xy){
 let x0=Infinity,x1=-Infinity,y0=Infinity,y1=-Infinity;
 for(const i of indices){let [x,y]=r.xy[i];x0=Math.min(x,x0);x1=Math.max(x,x1);y0=Math.min(y,y0);y1=Math.max(y,y1)}
 const cx=(x0+x1)/2,cy=(y0+y1)/2;
 let ds=[],best=Infinity;
 for(let h=0;h<indices.length;h++){
 const i=indices[h],[x,y]=r.xy[i],d=(x-cx)**2+(y-cy)**2;
 if(d<best){chosen=i;best=d}
 if(h%Math.ceil(indices.length/25)===0){
 let s=Infinity;for(const j of indices){const u=(x-r.xy[j][0])**2+(y-r.xy[j][1])**2;if(u>0&&u<s)s=u}
 if(Number.isFinite(s))ds.push(Math.sqrt(s))}
 }
 loc={cx,cy,w:x1-x0||1,h:y1-y0||1,spacing:ds.sort((a,b)=>a-b)[ds.length>>1]||1}
 }
}
function show(){
 top();if(ro)ro.disconnect();
 if(page==='book')return guide();if(page==='time')return act(historyPage());
 let stat=(i,v,s)=>'<span>'+I(i)+'<b>'+fmt(v)+'</b> '+s+'</span>';
 main.innerHTML='<div class="head"><div><div class="meta"><h1>'+esc(title())+'</h1>'+(snapshot()?'<span class="badge">'+t('阶段结果','Partial results')+'</span>':'')+(demo()?'<span class="badge">'+t('模拟示例','Simulated example')+'</span>':'')+'</div><div class="stats">'+[stat('spot',report.spots,t('空间点位','spots')),stat('cells',report.cells,t('参考细胞','reference cells')),stat('dna',report.shared,t('共有基因','shared genes'))].join('<i></i>')+'</div></div><div class="row">'+(report.preprocessing?intakeButton('qc',t('预处理报告','QC report')):'')+btn('import',t('导入数据','Import data'),'upload')+btn('export',t('导出结果','Export results'),'save','btn primary')+'</div></div>'+
 '<div class="layout"><aside id="settings" class="card settings"></aside><section class="card result" id="result"></section></div>'+
 '<div class="bottom">'+(job?btn('demo',t('返回模拟示例','Back to demo'),'work','plain'):I('book')+t('示例使用模拟数据。更改设置不会改写现有结果。','Simulated example. Changes to settings leave existing results intact.'))+'<div class="space"></div>'+btn('inputs',t('下载示例数据','Sample data'),'save','plain')+btn('book',t('查看输入格式','Input formats'),'book','plain')+'</div>';
 settings();result();
}


const proj=()=>!isAnn()&&(!r.raw||!r.detail.measured[col]||r.mode==='projection');
const geneName=()=>r.names[col], val=i=>r[layer]?.[i]?.[col], ordered=()=>r.names.map((_,i)=>i).sort((i,j)=>means[j]-means[i]);
const level=()=>isAnn()?(layer==='dominant'?t('主导类型','Dominant type'):t('细胞占比','Fraction')):({raw:t('实测表达','Observed'),projection:t('参考投影','Projection'),values:t('恢复结果','Recovered')})[layer];
const shade=x=>{const rgb=[[48,19,86],[72,94,154],[20,157,155],[128,198,94],[255,228,88]];let f=4*Math.max(0,Math.min(x,1)),k=Math.min(3,Math.floor(f));return 'rgb('+rgb[k].map((a,i)=>Math.round(a+(f-k)*(rgb[k+1][i]-a))).join(',')+')'};
function result(){
 if(ro)ro.disconnect();const a=isAnn();
 if(proj())layer='projection';
 scale=a?1:0;
 if(!a)for(const key of (proj()?['projection']:['raw','projection','values']))for(const i of indices)scale=Math.max(scale,r[key]?.[i]?.[col]??0);
 let opts=a?[['dominant',t('主导类型','Dominant')],['values',t('细胞占比','Fraction')]]:[['raw',t('实测','Observed')],['projection',t('参考投影','Projection')],['values',t('恢复结果','Recovered')]];
 let tip=a?(layer==='dominant'?t('颜色表示估计占比最高的细胞类型。','Color shows the largest estimated fraction.'):t('各点位使用相同的 0–100% 色标。','All spots use a fixed 0–100% scale.')):proj()?(r.mode==='projection'?t('仅参考投影，未执行局部恢复。','Projection only, without local recovery.'):t('该基因在切片中未测，仅显示参考投影。','Not measured in this section. Projection only.')):t('同一基因三幅图共用色标，实测值已换算到每细胞。','Shared scale per gene. Observations are per-cell means.');
 if(!r.xy)tip=t('未提供坐标，按点位列出结果。','Coordinates unavailable. Table view only.');
 $('result').innerHTML='<div class="innerline"><h2>'+(!r.xy?t('点位结果','Spot values'):t('空间分布','Spatial map'))+'</h2>'+
 (sections.length>1?select('section',sections.map(v=>[v,v]),section):'')+
 (a?'':select('gene',r.names.map((s,i)=>[i,s]),col))+
 '<div class="seg">'+opts.map(([k,s])=>btn('layer:'+k,s,'',layer===k?'selected':'',proj()&&k!=='projection'?'disabled':'')).join('')+'</div><div class="space"></div>'+
 (comparison?btn('compare',t('方法对比','Compare')+' · '+(1+comparison.methods.filter(v=>v.status==='ok').length),'work','comparebtn'):'')+
 (r.xy?icon('picture','pic',t('保存当前视图为 PNG','Save view as PNG')):'')+icon('full','expand',t('全屏查看','Full screen'))+'</div>'+
 (comparison?.methods.some(x=>x.status!=='ok')?'<div class="statushint">'+t('部分对照未通过，请点“方法对比”查看原因。','Some controls failed. Open Compare for details.')+'</div>':'')+
 '<div class="view"><div class="plot">'+(r.xy?'<canvas id="map" tabindex="0" aria-label="'+t('切片空间分布，点击查看点位，用方向键切换点位','Spatial distribution. Click or use arrows to inspect.')+'"></canvas><div id="pop" class="pop" hidden></div><div class="tools">'+icon('out','minus',t('缩小','Zoom out'))+'<span id="zoom"></span>'+icon('in','plus',t('放大','Zoom in'))+'<i></i>'+icon('fit','fit',t('还原视图','Fit to view'))+'</div><div class="hint">'+t('滚轮缩放 · 拖动平移','Scroll to zoom · Drag to pan')+'</div>':'<div class="list" id="list"></div>')+'</div><aside id="legend" class="legend"></aside></div>'+
 '<div class="foot">'+(job&&job.stage==='done'?btn('runtime',esc(outcome(job))+' · '+duration(job.seconds||0)+I('down'),'ok','runtime '+(skippedCount(comparison?.methods)?'attention':''),'title="'+t('查看各方法用时','View runtime by method')+'"'):'<span class="ok">'+I('ok')+(snapshot()?t('阶段结果','Interim'):t('示例结果','Example results'))+'</span>')+'<span>'+I('chip')+esc(String(r.device).toUpperCase())+'</span><span class="text">'+tip+'</span></div>';
 legend();if(r.xy)canvas();else table()
}
function legend(){
 const a=isAnn(),order=a?ordered():[];
 const ramp='<div><div class="ramp"></div><div class="legendtitle note"><span>0</span><span>'+(a?'100%':num(scale))+'</span></div></div>';
 $('legend').innerHTML=(a?'<div class="legendtitle"><h3>'+t('平均细胞占比','Mean fractions')+'</h3>'+btn('all',t('全部','All'),'','')+'</div>'+
 '<div class="stack">'+order.map(k=>'<div style="flex:'+means[k]+';background:'+pal[k]+'"></div>').join('')+'</div>'+
 '<div class="legendlist">'+order.map(k=>btn('type:'+k,'<span class="swatch" style="background:'+pal[k]+'"></span>'+esc(r.names[k])+'<b>'+pct(means[k])+'</b>','','choice '+(layer==='dominant'?(filter===k?'selected':filter<0?'':'dim'):(k===col?'selected':'')))).join('')+'</div>'+
 (layer==='dominant'?'<div class="note">'+t('点击类型可高亮对应点位','Select a type to highlight spots')+'</div>':ramp):
 '<div class="legendtitle"><h3>'+esc(geneName())+'</h3><span class="badge">'+level()+'</span></div><div><p class="note">'+(r.mode==='projection'?esc(r.units):t('每细胞分子数','Molecules per cell'))+'</p>'+ramp+'</div>'+
 '<div class="numbers">'+line(t('点位均值','Spot mean'),num(indices.reduce((s,i)=>s+val(i),0)/indices.length))+line(t('分析点位','Spots'),fmt(indices.length))+'</div><div class="'+(proj()?'notice':'note')+'">'+
 (proj()?(r.mode==='projection'?t('未使用局部实测值。','No local observations used.'):t('空间矩阵中没有这个基因。未测不能按零表达处理。','This gene was absent from the spatial panel. Missing is not zero.')):t('切换上方图层，比较同一批点位的实测值、参考投影和局部恢复值。','Switch layers to compare observations, projections and local recovery at the same spots.'))+'</div>')+
 '<div class="inspect"><h3>'+t('点位详情','Spot details')+'</h3><div id="numbers" class="numbers"></div></div>';
 inspect()
}
function line(l,v){return '<p><span>'+esc(l)+'</span><b>'+esc(v)+'</b></p>'}
function inspect(){
 let i=chosen,k=layer==='dominant'?dominant[i]:col;
 $('numbers').innerHTML=line(t('点位 ID','Spot ID'),r.ids[i])+(isAnn()?
 line(layer==='dominant'?t('主导类型','Dominant type'):t('细胞类型','Cell type'),r.names[k])+line(t('估计占比','Est. fraction'),pct(r.values[i][k])):
 (proj()?'':line(t('实测','Observed'),num(r.raw[i][k])))+line(t('参考投影','Projection'),num(r.projection[i][k]))+(proj()?'':line(t('恢复后','Recovered'),num(r.values[i][k]))))
}
function table(){
 let a=layer==='dominant',stats=indices.filter(i=>!a||filter===-1||dominant[i]===filter);
 $('list').innerHTML='<table><thead><tr><th>ID</th><th>'+esc(a?level():geneName())+'</th><th>'+t('占比','Fraction')+'</th></tr></thead><tbody>'+
 stats.map(i=>'<tr data-a="spot:'+i+'" class="'+(i===chosen?'active':'')+'"><td>'+esc(r.ids[i])+'</td><td>'+esc(r.names[a?dominant[i]:col])+'</td><td>'+pct(r.values[i][a?dominant[i]:col])+'</td></tr>').join('')+'</tbody></table>';
}
let adjust;
function canvas(){
 let m=$('map'),pop=$('pop'),ctx=m.getContext('2d'),w,h,f,ox,oy,radius,drag=null;
 const colors=indices.map(i=>layer==='dominant'?(filter<0||filter===dominant[i]?pal[dominant[i]]:'#e7ebf3'):shade(val(i)/(scale||1)));
 function draw(){
   let dpr=Math.max(2,Math.min(3,window.devicePixelRatio||1));w=m.clientWidth;h=m.clientHeight;if(!w||!h)return;
   if(m.width!==Math.round(w*dpr)||m.height!==Math.round(h*dpr)){m.width=Math.round(w*dpr);m.height=Math.round(h*dpr)}
   ctx.setTransform(dpr,0,0,dpr,0,0);ctx.fillStyle='white';ctx.fillRect(0,0,w,h);
   f=zoom*Math.min((w-40)/(loc.w+loc.spacing*1.6),(h-85)/(loc.h+loc.spacing*1.6));
   ox=w/2+dx-loc.cx*f;oy=h/2-19+dy-loc.cy*f;
   radius=Math.min(15*zoom,Math.max(1.1,loc.spacing*f*.474));
   for(let a=0;a<indices.length;a++){
     const i=indices[a],[u,v]=r.xy[i],x=u*f+ox,y=v*f+oy;
     if(x< -radius||y< -radius||x>w+radius||y>h+radius)continue;
     ctx.beginPath();ctx.arc(x,y,radius,0,Math.PI*2);ctx.fillStyle=colors[a];ctx.fill()
   }
   const [u,v]=r.xy[chosen];ctx.beginPath();ctx.arc(u*f+ox,v*f+oy,radius+1.5,0,Math.PI*2);ctx.strokeStyle='#fff';ctx.lineWidth=4;ctx.stroke();ctx.lineWidth=2;ctx.strokeStyle='#172740';ctx.stroke();
   $('zoom').textContent=Math.round(zoom*100)+'%';
 }
 paint=draw;ro=new ResizeObserver(draw);ro.observe(m);draw();
 function near(x,y){
   let k=-1,best=Math.max(10,radius*1.7)**2;
   for(let i of indices){let a=r.xy[i],d=(x-(a[0]*f+ox))**2+(y-(a[1]*f+oy))**2;
    if(d<best){k=i;best=d}}
   return k
 }
 adjust=(amt,x=w/2,y=h/2-19)=>{
   let z=Math.min(12,Math.max(.5,zoom*amt)),k=z/zoom;
   dx=dx*k+(x-w/2)*(1-k);dy=dy*k+(y-h/2+19)*(1-k);zoom=z;
   pop.hidden=true;draw()
 };
 m.onwheel=e=>{e.preventDefault();adjust(e.deltaY<0?1.15:1/1.15,e.offsetX,e.offsetY)};
 m.onpointerdown=e=>{drag={x:e.clientX,y:e.clientY,dx,dy};m.setPointerCapture(e.pointerId);pop.hidden=true};
 m.onpointermove=e=>{
  if(drag){dx=drag.dx+e.clientX-drag.x;dy=drag.dy+e.clientY-drag.y;draw();return}
  let x=e.offsetX,y=e.offsetY,i=near(x,y);pop.hidden=i<0;if(i<0)return;
  let k=layer==='dominant'?dominant[i]:col;
  pop.innerHTML='<strong>'+esc(r.ids[i])+'</strong>'+esc(r.names[k])+' · '+(isAnn()?pct(r.values[i][k]):num(val(i)));
  pop.style.left=Math.max(4,Math.min(x+14,w-pop.offsetWidth-6))+'px';pop.style.top=Math.max(5,y-pop.offsetHeight-10)+'px'
 };
 m.onpointerup=e=>{
   if(drag&&Math.hypot(e.clientX-drag.x,e.clientY-drag.y)<4){let i=near(e.offsetX,e.offsetY);if(i>=0){chosen=i;inspect();draw()}}
   drag=null;
 };
 m.onpointercancel=()=>{drag=null};m.onpointerleave=()=>{pop.hidden=true};
 m.onkeydown=e=>{if(e.key.startsWith('Arrow')){e.preventDefault();chosen=indices[(indices.indexOf(chosen)+indices.length+(['ArrowDown','ArrowRight'].includes(e.key)?1:-1))%indices.length];inspect();draw()}}
}
function download(b,name){
 let a=document.createElement('a');a.href=URL.createObjectURL(b);a.download='SpaAnno_'+name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),15000)
}
function picture(){
 let m=$('map'),pic=document.createElement('canvas'),s=2,a=layer==='dominant',list=a?ordered():[];
 let w=Math.max(540,m.clientWidth),h=Math.max(m.clientHeight,140+list.length*26);
 pic.width=(w+300)*s;pic.height=(h+114)*s;
 const ctx=pic.getContext('2d');ctx.scale(s,s);ctx.fillStyle='white';ctx.fillRect(0,0,w+300,h+114);
 const ink=(x,y,str,size=14,b=false,mw=260)=>{ctx.fillStyle='#172740';ctx.font=(b?'bold ':'')+size+'px "Segoe UI", "Microsoft YaHei UI", sans-serif';ctx.fillText(str,x,y,mw)};
 ink(28,38,'SpaAnno  /  '+title()+(demo()?t('  ·  模拟示例','  ·  Simulated'):'')+'  /  '+level(),21,true,w+254);
 ink(28,67,section+'     n = '+indices.length+'     '+Math.round(zoom*100)+'%',14,false,w);
 ctx.drawImage(m,20,85,m.clientWidth,m.clientHeight);
 if(a){ink(w+50,114,t('细胞类型','Cell type'),16,true);list.forEach((j,i)=>{ctx.fillStyle=pal[j];ctx.fillRect(w+50,134+26*i,13,13);ink(w+75,145+26*i,r.names[j],14,false,210)});
 if(filter>=0)ink(w+50,160+list.length*26,t('高亮 ','Highlighted ')+r.names[filter],13)}
 else{ink(w+50,114,geneName(),17,true);for(let i=0;i<200;i++){ctx.fillStyle=shade(i/199);ctx.fillRect(w+50+i,135,1,14)}ink(w+50,171,'0');ink(w+213,171,isAnn()?'100%':num(scale));ink(w+50,200,r.units,13)}
 ink(28,h+95,t('圈选点位 ','Selected spot ')+r.ids[chosen],12,false,w+230);
 pic.toBlob(b=>download(b,r.task+'_'+layer+'.png'))
}


const dl=(a,label,info,i)=>btn(a,'<span><strong>'+label+'</strong><small>'+info+'</small></span>',i,'download');
function previewNote(){
 dialog(t('在本机运行 SpaAnno','Run SpaAnno locally'),'<p>'+t('这个预览文件可以查看和导出四组示例结果。要分析自己的数据，请在解压后的 SpaAnno 目录完成安装，再运行 python server.py。','This preview contains four completed example runs. To analyze your own data, use the local launcher or run server.py.')+'</p><div class="end">'+btn('close',t('返回','Back'))+btn('inputs',t('下载示例输入','Sample inputs'),'save','btn primary')+'</div>')
}

// The browser supplies bytes only for the selection. An absolute client path is never sent.
let inbox, importerVersion=0;
const folderIcon='<svg aria-hidden="true" viewBox="0 0 24 24"><path d="M3 18V6q0-2 2-2h5l2.5 3H19q2 0 2 2v9q0 2-2 2H5q-2 0-2-2ZM3 10h18"/></svg>';
const importSteps=i=>'<div class="intakeSteps">'+[t('选择数据','Choose data'),t('核对匹配','Check pairing'),t('预检与分析','Validate & run')].map((v,k)=>'<span class="'+(i>=k?'current':'')+'"><i>'+(k<i?I('ok'):k+1)+'</i>'+v+'</span>').join('<b></b>')+'</div>';
const intakeKeys=()=>['reference','query','ref_species','query_species','same_species','align_case','labels','coords','label','section','donor','cells','xy','ref_xy','ref_x','ref_y','x','y','ref_axis','query_axis','ref_layer','query_layer','ref_orientation','query_orientation','ref_assay','query_assay','ref_id','query_id','grid_width','min_grid','ref_umi','query_umi','ref_genes','query_genes','ref_mito','query_mito','min_ref_cells','grid','trust_rds','drop_empty','allow_missing','target_genes','name','expected'];
function rememberInputs(){
 if(!inbox)return;
 for(const k of intakeKeys()){
   const x=$('imp_'+k);if(x)inbox.options[k]=x.type==='checkbox'?x.checked:x.value.trim()
 }
}
const intakeButton=(action,name,style='btn')=>btn('intake:'+action,name,'',style);
function closeBuffer(obj){
 if(obj?.key){const k=obj.key;obj.key=null;request('/intake/'+k+'/close',{}).catch(()=>{})}
}
function stopImport(){
 importerVersion++;closeBuffer(inbox);inbox=null
}
function folderWelcome(){
 stopImport();
 let opt={drop_empty:true,expected:c.expected_cells,grid_width:c.grid_width,min_grid:1,ref_mito:100,query_mito:100,target_genes:demo()&&[defaults().genes,r.names.join(' ')].includes(c.genes)?'':c.genes};
 for(const [fld,key,def] of [['label','label_key','cell_type'],['xy','xy_key','spatial'],['section','section_key','section'],['donor','donor_key','donor'],['cells','cells_key','n_cells'],['ref_layer','reference_layer','auto'],['query_layer','query_layer','auto']])if(c[key]!==def)opt[fld]=c[key];
 inbox={files:new Map(),options:opt,cfg:{...c,controls:[...c.controls]},view:null};
 welcomeView()
}
function fileButtons(){
 return '<input hidden type="file" id="intakeDirectory" multiple webkitdirectory><input hidden type="file" id="intakeFiles" multiple accept=".zip,.tar,.gz,.tgz,.h5,.h5ad,.csv,.mtx,.tsv,.txt,.rds,.hdf5,.parquet">'
}
function welcomeView(){
 dialog(t('导入数据','Import data'),importSteps(0)+
 '<div class="dropFolder" id="dropFolder"><div class="folderGlyph">'+folderIcon+'</div><h3>'+t('选择研究数据所在的文件夹','Choose a dataset folder')+'</h3><p>'+t('放入带细胞类型的参考数据和待分析的空间数据。分开放也可以，识别后可继续添加。','Include labeled reference cells and a spatial sample. Add more folders or files after scanning.')+'</p><div class="row">'+intakeButton('directory',folderIcon+t('选择文件夹','Choose folder'),'btn primary')+intakeButton('files',t('选择文件或压缩包','Files or archives'))+'</div><small>H5AD · 10x H5 · MTX · CSV / TSV · RDS · ZIP / TAR / GZ</small></div>'+fileButtons()+
 '<div class="folderInfo">'+I('lock')+'<div><b>'+t('只在本机读取','Local processing only')+'</b><p>'+t('只选本次分析所需的目录。浏览器可能提示上传，文件只传到本机工作台。RDS 需确认来源后才能读取。','Choose only the dataset directory. Browser uploads go to this computer. RDS files require confirmation.')+'</p></div></div>'+
 '<div class="end"><span class="note">'+taskName(taskKey(inbox.cfg))+'</span><div class="space"></div>'+intakeButton('manual',t('逐项指定文件','Manual import'),'plain')+'</div>');
 modal.className='folderModal'
}
function intakeError(msg){
 dialog(t('请检查导入数据','Check your files'),'<div class="warn">'+esc(msg)+'</div><div class="end">'+intakeButton('restart',t('重新选择','Start over'))+(inbox?.view?intakeButton('back',t('返回设置','Back to settings'),'btn primary'):'')+'</div>');
}
async function scanLocal(files){
 if(!inbox||!files.length)return;
 rememberInputs();
 const obj=inbox, seq=++importerVersion;
 const accepted=/\.(?:(?:h5ad|h5|hdf5|csv|tsv|txt|mtx|rds|parquet)(?:\.gz)?|zip|tar|tgz|tar\.gz)$/i;
 let n=0;
 for(const f of files){
  const path=f.webkitRelativePath||f.name;
  if(!accepted.test(path)||!f.size||path.split('/').some(s=>s.startsWith('.')||['__MACOSX','__pycache__','sealed_truth','test_only','node_modules'].includes(s)))continue;
  const current=obj.files.get(path);
  if(current&&current!==f){
   return intakeError(t('存在同名文件，请选择包含各自子目录的共同父目录，或改名后重试。','Conflicting filenames. Select their parent folder or rename the files.'))
  }
  obj.files.set(path,f);n++
 }
 if(!n&&files.some(f=>/\.(?:fastq|fq|bam|cram|sra)(?:\.gz)?$/i.test(f.name)))return intakeError(t('当前目录只有原始测序文件。请先使用测序平台的流程生成表达计数矩阵和空间坐标，再选择输出目录。','Sequencing reads need platform processing first. Select the output folder with a count matrix and positions.'));
 if(!n)return intakeError(t('没有新增可读取的矩阵或表格。请选择数据目录或文件。','No new supported files found. Select a folder with a count matrix.'));
 const valid=()=>inbox===obj&&seq===importerVersion&&modal.open;
 dialog(t('正在识别输入','Inspecting inputs'),importSteps(0)+'<div class="loadbar"></div><p id="readingFiles">'+t('正在核对文件清单…','Checking file list…')+'</p><div class="end">'+intakeButton('cancel',t('取消','Cancel'))+'</div>');
 modal.className='folderModal';
 try{
   const batch=await request('/api/intake',[...obj.files].map(([name,f])=>({name,size:f.size})));
   if(!valid()){closeBuffer(batch);return}
   closeBuffer(obj);obj.key=batch.key;
   const base='/intake/'+batch.key+'/';
   for(const [i,name] of batch.files.entries()){
     if(!valid()){closeBuffer(obj);return}
     $('readingFiles').textContent=t('正在本机读取 ','Reading locally ')+(i+1)+' / '+batch.files.length+' · '+obj.files.get(name).name;
     await request(base+i,obj.files.get(name))
   }
   if(!valid()){closeBuffer(obj);return}
   $('readingFiles').textContent=t('检查矩阵、样本与附表，压缩文件将自动展开…','Inspecting matrices, samples and metadata. Unpacking archives…');
   await request(base+'scan',{});
   let info;
   while(valid()){
      info=await request(base+'report');
      if(!info.busy)break;
      await new Promise(resolve=>setTimeout(resolve,350))
   }
   if(!valid()){closeBuffer(obj);return}
   if(info.error)throw Error(info.error);
   info.past=await request('/api/references');
   if(!valid()){closeBuffer(obj);return}
   const last=obj.view,o=obj.options;
   for(const k of ['reference','query','labels','coords']){
     const src=['reference','query'].includes(k)?'matrices':'tables';
     if(k==='reference'&&info.past.some(v=>v.id===o[k]))continue;
     const old=last?.[src]?.find(v=>v.id===o[k]);
     o[k]=info[src].find(v=>old&&old.name===v.name)?.id||info[k]||''
   }
   if(!last||!last.matrices.some(m=>m.name===info.matrices.find(q=>q.id===o.query)?.name))o.grid=undefined;
   obj.view=info;setExampleLinks();reviewPair()
 }catch(e){if(valid()){if(!obj.key||obj.view)obj.view=null;intakeError(e.message)}}
}
function setExampleLinks(role){
 const {view:v,options:o}=inbox;
 const ref=[...v.matrices,...v.past].find(m=>m.id===o.reference),query=v.matrices.find(m=>m.id===o.query);
 if(role==='reference'||(!role&&!o.labels))o.labels=ref?.labels||'';
 if(role){
    const fields=role==='reference'?['ref_axis','ref_layer','ref_orientation','ref_assay','ref_xy','ref_x','ref_y','ref_id','label']:['query_axis','query_layer','query_orientation','query_assay','query_id','xy','x','y','cells'];
    for(const f of fields)delete o[f]
 }
 if(role==='query'||(!role&&!o.coords))o.coords=query?.coords||'';
 if(!role||role==='query'){
    if(role||o.grid==null)o.grid=!!query?.single&&inbox.cfg.mode!=='percell';
    if(role||!o.name)o.name=query?query.name.split('/').pop().replace(/(?:\.gz)?$/,'').replace(/\.[^.]+$/,''):''
 }
 if(role){o.trust_rds=false;o.same_species=false;o.align_case=false;o[role==='reference'?'ref_species':'query_species']=''}
}
function reviewPair(){
 const {view:v,options:o,cfg}=inbox;
 const speciesOptions=[['',t('自动识别或未知','Auto or unknown')],['mouse',t('小鼠','Mouse')],['human',t('人','Human')],['rat',t('大鼠','Rat')],['other',t('其他','Other')]];
 const r=[...v.matrices,...v.past].find(m=>m.id===o.reference),q=v.matrices.find(m=>m.id===o.query);
 const fmtM=m=>m.name+(m.shape?.length===2?' · '+fmt(m.shape[0])+' × '+fmt(m.shape[1]):'');
 const no=t('自动读取矩阵内字段','Use embedded fields'),blank=t('请选择矩阵…','Select a matrix…');
 const pick=(k,zh,us,list)=>field('imp_'+k,t(zh,us),select('imp_'+k,list,o[k]??''));
 const pastLabel=m=>t('历史参考 · ','Saved · ')+m.name+' · '+fmt(m.cells)+t(' 细胞',' cells')+' · '+new Date(m.time*1000).toLocaleString();
 const matrix=(k,zh,us)=>pick(k,zh,us,[['',blank],...v.matrices.map(m=>[m.id,fmtM(m)]),...(k==='reference'?v.past.map(m=>[m.id,pastLabel(m)]):[])]);
 const side=(k,zh,us)=>pick(k,zh,us,[['',no],...v.tables.map(m=>[m.id,m.name])]);
 const tx=(k,zh,us,ph='',type='text',attr='')=>field('imp_'+k,t(zh,us),'<input type="'+type+'" id="imp_'+k+'" placeholder="'+esc(ph||t('自动','Auto'))+'" value="'+esc(o[k]??'')+'" '+attr+'>');
 const numeric=(k,z,e,ph='0')=>tx(k,z,e,ph,'number','min="0" step="any"');
 const box=(k,zh,us)=>'<label class="optLine"><input type="checkbox" id="imp_'+k+'" '+(o[k]?'checked':'')+'><span>'+t(zh,us)+'</span></label>';
 const chooseFields=(k,zh,en,keys)=>tx(k,zh,en,'','text','list="keys_'+k+'"')+'<datalist id="keys_'+k+'">'+[...new Set(keys.filter(Boolean))].map(h=>'<option value="'+esc(h)+'"></option>').join('')+'</datalist>';
 const refCols=[...(r?.fields||[]),...(v.tables.find(m=>m.id===o.labels)?.fields||[])];
 const qCols=[...(q?.fields||[]),...(v.tables.find(m=>m.id===o.coords)?.fields||[])];
 const one=(m,k)=>{
   const kr=k==='ref',z=kr?'参考':'空间',e=kr?'Reference':'Spatial';
   if(!m)return '';
   if(m.kind==='h5ad')return chooseFields(k+'_layer',z+'表达层',e+' layer',m.layers)+chooseFields(k+'_axis',z+'基因列',e+' gene column',m.gene_keys||[]);
   if(m.kind==='RDS')return tx(k+'_assay',z+' R assay',e+' R assay');
   if(['CSV','TSV'].includes(m.kind))return pick(k+'_orientation',z+'矩阵的每一行',e+' matrix rows',[['',t('自动','Auto')],['rows',kr?t('细胞','Cells'):t('空间点','Spots')],['genes',t('基因','Genes')]]);
   return pick(k+'_axis',z+'基因标识',e+' gene identifiers',[['',t('自动匹配','Automatic')],['name',t('基因名','Gene names')],['id',t('原生 ID','Feature IDs')]])
 };
 const transfer=cfg.mode==='transfer',rds=[r,q].some(m=>m?.kind==='RDS');
 const detail=(zh,en,inner,opened=false)=>'<details class="intakeMore" '+(opened?'open':'')+'><summary>'+t(zh,en)+I('down')+'</summary>'+inner+'</details>';
 const grid=inner=>'<div class="grid">'+inner+'</div>';
 const status=m=>m?'<em>'+esc(m.kind)+'</em>':'';
 const count=v.matrices.length;
 const msg=!r||!q?t('请补充或指定一份带标签的参考和一份空间矩阵。一次选择一个目标矩阵。','Choose or add a labeled reference and a spatial matrix. Select one target matrix per analysis.'):r.id===q.id?t('参考与空间矩阵必须不同。','Choose two different matrices.'):rds&&!v.rscript?t('本机未检测到 Rscript。可安装 R 和对象对应的包，或改用 H5AD。','Rscript is unavailable. Install R and the object packages, or select H5AD.'):'';
 const tools=taskName(taskKey(cfg))+' · '+['SpaAnno',...cfg.controls.map(methodName)].join(', ');
 dialog(t('核对数据与预处理','Review inputs'),importSteps(1)+
 '<div class="sourceHead"><span>'+t('识别到 ','Detected ')+count+t(' 份矩阵',' matrices')+'</span><div class="space"></div>'+intakeButton('directory','＋ '+t('文件夹','Folder'),'plain')+intakeButton('files','＋ '+t('文件','Files'),'plain')+intakeButton('manual',t('逐项指定','Manual'),'plain')+intakeButton('restart',t('重选','Reset'),'plain')+'</div>'+fileButtons()+
 '<div class="sourceGrid"><div><h3>'+I('cells')+t('参考细胞','Reference')+status(r)+'</h3>'+
 matrix('reference',!r&&v.past.length?'矩阵或历史参考':'表达矩阵',!r&&v.past.length?'Matrix or saved reference':'Count matrix')+(r?.saved?'<p class="smallHint">'+esc(fmt(r.cells))+' '+t('细胞，','cells, ')+fmt(r.types)+t(' 类。复用上次质控后的矩阵。请核实组织与物种。',' types. Reuses post-QC counts. Verify tissue and species.')+'</p>':side('labels','细胞标签表','Cell labels'))+'</div><div><h3>'+I('spot')+t('空间样本','Spatial sample')+status(q)+'</h3>'+
 matrix('query','表达矩阵','Count matrix')+side('coords','坐标与元数据','Coordinates & metadata')+'</div></div>'+
 (!r&&v.past.length?'<p class="smallHint">'+t('也可以从参考下拉框中选择本机已分析过的同物种、同组织参考。','You can also choose a saved reference for the same tissue and species.')+'</p>':'')+
 (msg?'<div class="warn">'+esc(msg)+'</div>':'')+
 (v.notes.length?detail('识别提示 · '+v.notes.length,'File notes · '+v.notes.length,'<p class="note">'+v.notes.map(esc).join('<br>')+'</p>',!count):'')+
 (rds?box('trust_rds','我确认所选 RDS 来源可信，允许 R 读取该对象。','I trust the selected RDS and allow R to read it.'):'')+
 (q?.single?'<p class="smallHint">'+t('检测到已分割单细胞。请核对下方网格边长和坐标单位。','Segmented cells detected. Check the grid width and coordinate units below.')+'</p>':'')+
 grid(tx('name','分析名称','Run name',t('空间样本','Spatial sample'))+(cfg.task==='enhance'?tx('target_genes','目标基因','Target genes',t('留空将建议最多 4 个基因','Empty suggests up to 4 genes')):'<div class="chosenTask"><b>'+t('当前分析','Current analysis')+'</b><p>'+esc(tools)+'</p></div>'))+
 (cfg.controls.includes('Cell2location')?numeric('expected','每点预期细胞数','Expected cells per spot','30'):'')+
 (cfg.mode==='counts'?'<p class="note">'+t('局部恢复需要实测细胞数。只有普通 Visium 矩阵和位置表时，可改选整基因预测。','Local recovery requires cell counts. With Visium counts and positions only, use whole-gene prediction.')+'</p>':'')+
 (transfer?grid(numeric('grid_width','训练网格边长 · 与参考坐标同单位','Training bin width in reference units','100')+'<p class="note">'+t('请确认边长与查询网格一致。示例的 4 不适用于所有数据。','Match the target grid. The example width of 4 is dataset-specific.')+'</p>'):'')+
 (cfg.mode==='percell'?'':detail('单细胞聚合为网格','Bin segmented cells',box('grid','每行是一个已分割细胞，按切片汇总到方形网格','Each row is a segmented cell. Sum counts within square bins per section.')+
 '<div id="binOptions" '+(o.grid?'':'hidden')+'>'+grid((transfer?'':numeric('grid_width','网格边长 · 与坐标同单位','Width in coordinate units','100'))+numeric('min_grid','每格最少细胞','Minimum cells per bin','1'))+'<p class="note">'+t('以 (0, 0) 为原点。每格细胞数直接由坐标统计。请勿对已有点位再次聚合。','Origin (0, 0). Cell counts come from the assigned cells. Do not re-bin spots.')+'</p></div>',!!o.grid))+
 detail('质控与过滤','Quality control', '<p class="note">'+t('默认不按低表达或线粒体比例过滤。移除记录或聚合网格时会先显示预检结果。','No low-expression or mitochondrial cutoffs by default. Review removed rows or binned cells before fitting.')+'</p>'+
 box('drop_empty','排除零计数行及注释时无有效共有计数的点','Remove zero-count rows and spots without usable shared counts in annotation')+
 box('allow_missing','排除未标注的参考细胞','Exclude reference cells missing labels')+
 grid(numeric('ref_umi','参考 · 最低总计数','Reference · min counts')+numeric('query_umi','空间 · 最低总计数','Spatial · min counts')+numeric('ref_genes','参考 · 最少检出基因','Reference · min genes')+numeric('query_genes','空间 · 最少检出基因','Spatial · min genes')+numeric('ref_mito','参考 · 线粒体上限 %','Reference · max MT %','100')+numeric('query_mito','空间 · 线粒体上限 %','Spatial · max MT %','100')+numeric('min_ref_cells','基因至少在多少个参考细胞中检出','Minimum reference cells per gene')))+
 detail('高级参数与字段名','Advanced fields & layers',grid(pick('ref_species','参考物种','Reference species',speciesOptions)+pick('query_species','空间物种','Spatial species',speciesOptions))+
 box('same_species','已核实参考与空间数据为同一物种','I verified that both samples are from the same species')+
 (cfg.mode!=='reference'?box('align_case','仅对唯一匹配的基因，按参考统一大小写','Match unique gene symbols to reference case'):'')+grid(chooseFields('label','细胞类型','Cell type',refCols)+chooseFields('section','切片编号','Section',[...qCols,...refCols])+
 (cfg.mode==='counts'?chooseFields('cells','每点细胞数','Cells per spot',qCols):'')+(transfer?chooseFields('donor','供体','Donor',refCols):'')+
 one(r,'ref')+one(q,'query')+(o.labels?tx('ref_id','参考表 ID 列','Reference ID column'):'')+(o.coords?tx('query_id','空间表 ID 列','Spatial ID column'):'')+
 (q?.kind==='h5ad'?chooseFields('xy','空间 obsm 键','Spatial obsm key',q.obsm):'')+
 chooseFields('x','空间 X 列','Spatial X',qCols)+chooseFields('y','空间 Y 列','Spatial Y',qCols)+
 (transfer?chooseFields('ref_xy','参考 obsm 键','Reference obsm key',r?.obsm||[])+chooseFields('ref_x','参考 X 列','Reference X',refCols)+chooseFields('ref_y','参考 Y 列','Reference Y',refCols):'')))+
 '<div class="importActions"><span class="note">'+t('有疑问时先预检，原文件不变。','Review warnings before fitting. Originals stay intact.')+'</span><div class="space"></div>'+intakeButton('check',t('仅预检','Validate only'))+intakeButton('analyze',t('检查并分析','Validate & run'),'btn primary')+'</div>');
 modal.className='folderModal pairing';
 for(const k of ['reference','query','labels','coords']){
   const el=$('imp_'+k);if(!el)continue;
   el.title=el.selectedOptions[0]?.textContent||'';
   el.onchange=()=>{rememberInputs();if(k==='reference'||k==='query')setExampleLinks(k);reviewPair()}
 }
 if($('imp_grid'))$('imp_grid').onchange=()=>{$('binOptions').hidden=!$('imp_grid').checked};
 const valid=()=>!msg&&(!rds||$('imp_trust_rds').checked);
 const refresh=()=>modal.querySelectorAll('.importActions button').forEach(el=>el.disabled=!valid());refresh();
 if(rds)$('imp_trust_rds').onchange=refresh
}
async function runSelection(autorun){
 rememberInputs();const current=inbox, o={...current.options},cfg=current.cfg;
 const genes=cfg.task==='enhance'?(o.target_genes||'').split(/[,，;；\s]+/).filter(Boolean):[];
 const params={...cfg,genes,source:null,title:o.name||'SpaAnno',grid_width:Number(cfg.mode==='transfer'?o.grid_width:cfg.grid_width),expected_cells:Number(o.expected||cfg.expected_cells),intake:{...o,key:current.key,auto_genes:cfg.task==='enhance'&&!genes.length},autostart:autorun};
 dialog(t('准备分析','Preparing analysis'),importSteps(2)+'<div class="loadbar"></div>');
 try{
  const j=await request('/api/new',params);
  current.id=j.id;const checked=await request('/job/'+j.id+'/check',{});
  if(modal.open&&inbox===current)track(checked);else follow(j.id)
 }catch(e){intakeError(e.message)}
}
function importReport(q){
 const f=q?.preprocessing;
 if(!f)return '';
 const x=f.reference,y=f.query;
 const format=v=>v==null?'—':fmt(Number(v.toFixed(2)));
 const row=(zh,en,a,b)=>'<tr><td>'+t(zh,en)+'</td><td>'+format(a)+'</td><td>'+format(b)+'</td></tr>';
 const removal=(v,k)=>v.removed?.[k]||0;
 return '<div class="qcHeader"><h3>'+t('预处理报告','Preprocessing')+'</h3><span>'+esc(x.kind)+' / '+esc(y.kind)+'</span></div>'+
 '<table class="qcTable"><thead><tr><th>'+t('检查项','Check')+'</th><th>'+t('参考','Reference')+'</th><th>'+t('空间','Spatial')+'</th></tr></thead><tbody>'+
 row('原始行数','Input rows',x.input_rows,y.input_rows)+
 '<tr><td>'+t('物种','Species')+'</td>'+[x,y].map(u=>'<td>'+esc(({mouse:t('小鼠','Mouse'),rat:t('大鼠','Rat'),human:t('人','Human'),other:t('其他','Other')})[u.species]||t('未知','Unknown'))+'</td>').join('')+'</tr>'+
 (x.saved_reference?'<tr><td>'+t('历史参考','Saved reference')+'</td><td>'+t('质控后','Post-QC')+'</td><td>—</td></tr>':'')+
 (y.outside_tissue?row('组织外点','Outside tissue',null,y.outside_tissue):'')+
 row('每行计数中位数','Median counts',x.median_counts,y.median_counts)+row('检出基因中位数','Median genes',x.median_genes,y.median_genes)+row('线粒体中位数 %','Median MT %',x.median_mt_percent,y.median_mt_percent)+
 [['zero','零计数','Empty'],['low_counts','计数不足','Low counts'],['low_genes','基因不足','Few genes'],['unlabelled','缺标签','Unlabeled'],['mitochondrial','线粒体超限','High MT']].map(([k,z,e])=>removal(x,k)||removal(y,k)?row(z,e,removal(x,k),removal(y,k)):'').join('')+
 row('质控后行数','After QC',x.after_qc,y.after_qc)+(y.empty_shared?row('无有效共有计数','Empty shared panel',null,y.empty_shared):'')+
 row('用于分析','Sent to analysis',x.retained,y.retained)+'</tbody></table>'+
 (y.grid?'<div class="gridBadge">'+t('保留细胞 ','Cells ')+fmt(y.grid.kept_cells)+' · '+t('网格 ','Bins ')+fmt(y.grid.kept_grids)+' · '+t('边长 ','Width ')+fmt(y.grid.width)+'</div>':'')+
 '<p class="note">'+t('细胞类型字段 ','Label column ')+esc(x.fields?.cell_type)+' · '+t('参考表达 ','Reference ')+esc(x.layer||x.assay||x.gene_axis||x.kind)+' · '+t('空间表达 ','Spatial ')+esc(y.layer||y.assay||y.gene_axis||y.kind)+'</p>'
}
function intakeAction(k){
 if(k==='manual'){stopImport();return importForm()}
 if(k==='restart')return folderWelcome();
 if(k==='files'||k==='directory')return $(k==='files'?'intakeFiles':'intakeDirectory').click();
 if(k==='cancel'){stopImport();modal.close();return}
 if(k==='back')return reviewPair();
 if(k==='check'||k==='analyze')return runSelection(k==='analyze');
 if(k==='qc')return dialog(t('输入检查','Input checks'),importReport(report)+'<div class="end">'+btn('close',t('关闭','Close'))+'</div>');
}
function backToPair(j){
 return inbox?.key&&inbox?.view&&inbox.id===j.id?intakeButton('back',t('调整预处理','Edit settings')):''
}
document.addEventListener('change',e=>{if(['intakeDirectory','intakeFiles'].includes(e.target.id))act(scanLocal([...e.target.files]))});
modal.addEventListener('close',()=>{if(!modal.open&&modal.classList.contains('folderModal'))stopImport()});

function importForm(){
 const file=(id,name,accept)=>field(id,name,'<input type="file" id="'+id+'" accept="'+accept+'">');
 dialog(t('导入数据','Import data'),'<p class="note">'+taskName(taskKey(c))+' · '+esc(modeOptions().find(([k])=>k===c.mode)[1])+'</p>'+
 intakeButton('restart',folderIcon+t('从文件夹自动识别','Detect from folder'))+textField('title',t('分析名称','Analysis name'),'')+
 file('ref_in',t('参考细胞矩阵 · H5AD / CSV','Reference cells · H5AD / CSV'),'.h5ad,.csv')+file('query_in',t('空间表达矩阵 · H5AD / CSV / 10x H5','Spatial matrix · H5AD / CSV / 10x H5'),'.h5ad,.csv,.h5')+
 '<div class="grid">'+file('labels',t('外部细胞标签 · CSV','Cell labels · CSV'),'.csv')+file('coords',t('外部坐标 · CSV','Coordinates · CSV'),'.csv')+'</div>'+
 (c.controls.includes('Cell2location')?textField('importExpected',t('每点预期细胞数 · Cell2location','Expected cells per spot · Cell2location'),c.expected_cells,'number'):'')+
 '<p class="note">'+t('H5AD 已包含标签或坐标时，对应的 CSV 留空。表格按首列 ID 匹配。','Skip extra CSVs for metadata already present in H5AD. The first CSV column identifies each row.')+'</p>'+
 '<details><summary>'+t('字段名和表达层','Fields and matrix layers')+I('down')+'</summary><div class="grid">'+
 fieldKeys().map(([k,s,e])=>textField(k,t(s,e))).join('')+'</div></details>'+
 '<div id="err"></div><div class="end">'+btn('close',t('取消','Cancel'))+btn('submit',t('检查输入','Validate inputs'),'ok','btn primary')+'</div>');
 $('title').placeholder=t('默认使用空间矩阵文件名','Default: spatial filename')
}
async function start(upload){
 let files={},params={...c,title:title(),source:job?.id||'demo',genes:c.task==='enhance'?c.genes.trim().split(/[,，;；\s]+/).filter(Boolean):[],grid_width:Number(c.grid_width)};
 const msg=s=>{if(upload)$('err').innerHTML='<div class="warn">'+esc(s)+'</div>';else notify(s)};
 if(params.task==='enhance'&&!params.genes.length)return msg(t('请先在分析设置中填写目标基因。','Enter target genes in settings first.'));
 if(params.mode==='transfer'&&!(params.grid_width>0))return msg(t('网格宽度应为正数。','Enter a positive grid width.'));
 if(params.mode!=='transfer')params.grid_width=100;
 if(upload){
   if(!$('ref_in').files[0]||!$('query_in').files[0])return msg(t('请同时选择两份表达矩阵。','Select both expression matrices.'));
   if($('importExpected')){
     params.expected_cells=Number($('importExpected').value);
     if(!(params.expected_cells>0&&params.expected_cells<1e6))return msg(t('请为 Cell2location 填写预期的每点细胞数。','Enter the expected cells per spot for Cell2location.'))
   }
   params.source=null;params.title=$('title').value.trim()||$('query_in').files[0].name.replace(/\.[^.]+$/,'');
   for(const k of ['ref_in','query_in','labels','coords']){
     const f=$(k).files[0];if(!f)continue;
     let ext=f.name.split('.').pop().toLowerCase();
     if(!(k==='ref_in'?['h5ad','csv']:k==='query_in'?['h5ad','csv','h5']:['csv']).includes(ext))return msg(t('文件格式不支持。','Unsupported file type.'));
     files[k+'.'+ext]=f
   }
   for(const el of modal.querySelectorAll('details input'))params[el.id]=el.value.trim()
 }
 dialog(t('准备输入','Preparing inputs'),'<div class="loadbar"></div><p>'+t('正在本机创建独立的运行目录。','Preparing a separate local run folder.')+'</p>');
 const sid=stageId,j=await request('/api/new',params);
 for(const [k,v] of Object.entries(files))await request('/job/'+j.id+'/'+k,v);
 const checked=await request('/job/'+j.id+'/check',{});
 if(modal.open&&sid===stageId)track(checked);else {follow(checked.id);notify(t('可从运行记录查看进度。','See History for progress.'))}
}
function headerTime(j){
 const el=$('live');
 if(!j?.eta||!['checking','running'].includes(j.stage)){
   if(el.dataset.a==='job:'+j.id){el.hidden=true;el.removeAttribute('data-a')}
   return
 }
 el.dataset.a='job:'+j.id;el.hidden=false;
 el.textContent=(j.stage==='running'?methodName(j.eta.method):stateName(j.stage))+' · '+(j.eta.overdue?t('重新估算中','Re-estimating'):t('约余 ','~ ')+duration(Math.round((j.eta.low+j.eta.high)/2)));
 el.title=j.title+' · '+range(j.eta)
}
function follow(id){
 if(offline)return;
 clearTimeout(bgTimer);bgId=id;
 const refresh=async()=>{
    if(bgId!==id)return;
    if(modal.open&&$('eta')){bgTimer=setTimeout(refresh,1600);return}
    try{
     const j=await request('/job/'+id+'/status');
     if(bgId!==id)return;headerTime(j);
     if(j.stage==='running'||j.stage==='checking'){bgTimer=setTimeout(refresh,2200);return}
     if(page==='time'&&!modal.open)act(historyPage());
     if(job?.id!==id||snapshot()){
       const b=$('live');b.dataset.a='job:'+id;b.hidden=false;b.textContent=outcome(j)+' · '+t('查看','View')
     }
    }catch(err){notify(err.message)}
 };
 bgTimer=setTimeout(refresh,450)
}
const stateName=k=>({checking:t('检查输入中','Checking'),running:t('计算中','Running'),failed:t('未完成','Failed'),ready:t('检查通过','Ready'),done:t('已完成','Completed'),cancelled:t('已取消','Cancelled')})[k]||k;
function duration(sec){
 const v=Math.max(0,Math.round(sec));
 if(v<60)return v+t(' 秒',' s');
 if(v<3600)return Math.floor(v/60)+t(' 分',' min')+(v%60?' '+v%60+t(' 秒',' s'):'');
 return Math.floor(v/3600)+t(' 小时',' h')+(v%3600>=60?' '+Math.floor(v%3600/60)+t(' 分',' min'):'')
}
const range=e=>duration(e.low)+(e.low===e.high?'':(t(' 至 ',' – ')+duration(e.high)));
function etaBlock(j){
 const e=j.eta;if(!e)return '<div class="loadbar"></div>';
 const check=j.stage==='checking',ready=j.stage==='ready';
 const msg=e.overdue?t('本步骤原估约 '+duration(e.initial_seconds)+'，正在等待新进度。','Initial estimate for this step was '+duration(e.initial_seconds)+'. Waiting for new progress.'):e.live?t('按实际训练进度更新。','Updated from training progress.'):e.from_history?t('参考本机相近任务的耗时。','Based on similar local runs.'):check?t('按输入规模粗估，首次检查可能更久。','Initial estimate. The first check may take longer.'):t('按输入规模和本次检查耗时估算。','Based on input size and the duration of this check.');
 const detail=e.detail;
 const breakdown=ready&&j.plan?.length>1?'<details class="etaBreak"><summary>'+t('各方法预估耗时','Estimates by method')+I('down')+'</summary>'+j.plan.map(item=>line(methodName(item.id),t('约 ','~ ')+duration(Math.max(1,item.seconds)))).join('')+'</details>':'';
 return '<div class="timing">'+
 (ready?'':'<div class="timingtop"><b>'+esc(check?t('检查矩阵和运行环境','Checking input and device'):methodName(e.method))+'</b><span>'+(check?'':t('方法 ','Method ')+e.index+' / '+e.total)+'</span></div>')+
 (detail?'<div class="note">'+esc(t(detail.zh||'',detail.en||''))+'</div>':'')+
 '<div class="eta"><div><small>'+ (ready?t('预计总耗时','Estimated runtime'):e.overdue?t('本步骤超出初始估计','Taking longer than expected'):t('预计剩余时间','Estimated time left'))+'</small><strong>'+(e.overdue?t('正在重新估算','Re-estimating'):range(e))+'</strong></div>'+
 (ready?'':'<div><small>'+t('已用时间','Elapsed')+'</small><b>'+duration(e.elapsed)+'</b></div>')+'</div>'+
 (ready?'':e.overdue?'<div class="loadbar"></div>':'<div class="track"><div style="width:'+Math.round(e.fraction*100)+'%"></div></div>')+
 '<div class="note">'+msg+(!ready&&e.early_stop?t('达到停止条件后可能提前结束。',' Training may stop early.'):'')+'</div>'+breakdown+'</div>'
}
function track(j){
 clearTimeout(bgTimer);headerTime(j);
 let s=j.stage,q=j.report,base='/job/'+j.id+'/',meta='<p class="note">'+esc(j.title)+' · '+taskName(taskKey(j.config))+'</p>';
 if(s==='done'){if(inbox?.id===j.id)stopImport();modal.close();return act(loadResult(j))}
 if(s==='checking'||s==='running'){
   if(s==='running'&&inbox?.id===j.id)stopImport();
   follow(j.id);
   dialog(stateName(s),meta+'<div id="eta" role="status">'+etaBlock(j)+'</div><p>'+t('可以关闭此窗口，稍后在「运行记录」中查看。请保持本地服务开启。','Close this dialog to continue in the background. Leave the local service running and check History.')+'</p><div class="end">'+btn('cancel:'+j.id,t('停止任务','Stop job'))+btn('partial:'+j.id,t('先看结果','Preview'),'work','btn','id="viewPartial" '+(j.can_view?'':'hidden'))+btn('close',t('后台运行','Hide'),'','btn primary')+'</div>');
   const sid=stageId;
   const poll=async()=>{if(!modal.open||sid!==stageId)return;let d=await request(base+'status');if(!modal.open||sid!==stageId)return;if(d.stage===s){$('eta').innerHTML=etaBlock(d);$('viewPartial').hidden=!d.can_view;headerTime(d);watch=setTimeout(()=>act(poll()),1200)}else track(d)};
   watch=setTimeout(()=>act(poll()),800);return
 }
 if(s==='ready'){
   let metrics=[[t('空间点位','Spots'),fmt(q.spots)],[t('参考细胞','Reference cells'),fmt(q.cells)],[t('细胞类型','Cell types'),Object.keys(q.types).length],[t('共有基因','Shared genes'),fmt(q.shared)],[t('切片数','Sections'),q.sections],[t('空间坐标','Coordinates'),q.spatial?t('已提供','Present'):t('未提供','Absent')],[t('预计使用设备','Available device'),(q.backend||j.config.device).toUpperCase()],[t('方法','Methods'),['SpaAnno',...(j.config.controls||[]).map(methodName)].join(' · ')]];
   dialog(stateName(s),meta+etaBlock(j)+'<div class="notice numbers">'+metrics.map(([k,v])=>line(k,v)).join('')+'</div>'+
     importReport(q)+(q.genes.length?'<div class="notice">'+q.genes.map(g=>esc(g.name)+(g.measured?'':t('（仅参考）',' (reference only)'))).join(' · ')+'</div>':'')+
     (q.warnings||[]).map(w=>'<div class="warn">'+esc(w)+'</div>').join('')+
     '<div class="end">'+backToPair(j)+btn('close',t('暂不运行','Later'))+btn('begin:'+j.id,t('开始计算','Start analysis'),'run','btn primary')+'</div>');
   modal.className='readyModal';return
 }
 dialog(stateName(s),meta+(j.error?'<p class="warn">'+esc(j.error)+'</p>':'')+'<div class="end">'+backToPair(j)+btn('log:'+j.id,t('下载日志','Download log'),'save')+(j.can_view?btn('partial:'+j.id,t('查看阶段结果','View partial results'),'work'):'')+btn('close',t('返回','Close'))+'</div>')
}
async function historyPage(){
 let n=++renderId;
 main.innerHTML='<div class="head"><h1>'+t('运行记录','History')+'</h1>'+btn('time',t('刷新','Refresh'),'reset')+'</div><div id="hist" class="card"></div>';
 let h=offline?{jobs:[]}:await request('/api/history');if(page!=='time'||renderId!==n)return;
 $('hist').innerHTML=h.jobs.map(j=>'<div class="tableitem"><div><b>'+esc(j.title)+'</b><div class="note">'+taskName(taskKey(j.config))+' · '+esc(new Date(j.updated*1000).toLocaleString())+'</div></div><div class="space"></div><span class="histeta">'+(j.seconds?duration(j.seconds):j.eta?(j.eta.overdue?t('超出预估','Over estimate'):t('约 ','Est. ')+range(j.eta)):'')+'</span><span class="badge '+(skippedCount(j.partial)?'attention':'')+'">'+outcome(j)+'</span>'+btn('job:'+j.id,t('查看','Open'))+'</div>').join('')+
 ['annotate','transfer','enhance','whole'].map(k=>'<div class="tableitem"><div><b>'+sampleName(k)+'</b><div class="note">'+(k==='transfer'?t('标注空间切片训练','Labeled-section training'):taskName(k))+' · CPU</div></div><div class="space"></div><span class="badge good">'+t('模拟示例','Simulated')+'</span>'+btn('example:'+k,t('查看','Open'))+'</div>').join('');
 clearTimeout(historyWatch);
 if(h.jobs.some(j=>['checking','running'].includes(j.stage)))historyWatch=setTimeout(()=>{if(page==='time'&&!modal.open&&renderId===n)act(historyPage())},4000);
 if(h.location)main.insertAdjacentHTML('beforeend','<p class="bottom">'+t('输入和输出保存在 ','Run folders · ')+esc(h.location)+'</p>')
}
function guide(){
 main.innerHTML='<div class="head"><h1>'+t('使用指南','User guide')+'</h1>'+btn('work',t('返回工作台','Workspace'),'work')+'</div><article class="card help">'+
 (offline?'<p class="notice">'+t('当前为离线预览，可浏览四组计算结果。要运行分析，请按使用手册安装并启动本地工作台。','Offline preview. Launch the local application to run analyses.')+'</p>':'')+
 t('<h2>先看模拟切片</h2><p>在左侧切换任务，查看同一张模拟皮层切片的三份预计算结果。选「细胞类型注释」下的「加用已标注的空间切片」可切换至另一套示例，含三张训练切片和一张空间查询切片。选择主导类型时，每个点只显示估计比例最大的类型。右侧百分数是本切片所有点位的平均预测比例，不是分类置信度。点选图中位置可查看单点结果。</p><h2>准备自己的数据</h2><p>参考矩阵按细胞 × 基因排列，空间矩阵按点位 × 基因排列。请使用未取对数的原始计数。H5AD 默认读取 layers[&quot;counts&quot;] 或 X，细胞类型从 obs.cell_type 读取，坐标来自 obsm[&quot;spatial&quot;]。CSV 首列为唯一 ID，首行为基因名。外部表分别提供 id,cell_type 和 id,x,y，必要时附 section、n_cells。Visium 需上传 filtered_feature_bc_matrix.h5 和对应的 tissue_positions 文件。</p><h2>选任务，再导入</h2><p>在左侧选任务和输入模式，点击「导入数据」并通过检查后开始计算。「运行分析」复用当前结果的输入。修改参数不会更改已完成结果。如果没有坐标，仅参考细胞注释仍可输出表格。使用已标注切片训练时，至少需要两位独立训练供体，切片、供体编号和坐标须齐全。</p><p>基因表达恢复需要坐标。原始总计数需提供每个点位的细胞数，也可输入已算好的每细胞均值。缺少细胞数时可选择整基因预测。整张切片未测的基因只有参考投影。恢复图是模型估计，不能视为独立观测。</p><h2>比较方法</h2><p>在「分析方法」里选择同任务的对照。右侧「方法对比」显示已完成的计算。点击任意一幅图可联动定位。图中只比较同一切片的相同点位与标签，不按预测强弱排名。整基因预测时，所有目标基因都从拟合面板排除。局部恢复只对实测基因比较，两者分开查看。</p><h2>时间和进度</h2><p>检查通过后先看预计总耗时，多种方法可展开查看各自的预估。运行时可隐藏进度窗口，点顶部时间重新打开。估算会随机器负载和实际训练进度变化。有对照时，SpaAnno 完成后就能点击「先看结果」。查看期间对照继续计算。设备选择仅作用于 SpaAnno，对照逐个使用 CPU 运行。</p><h2>保存和复现</h2><p>点击图片图标保存当前视图。完整结果包包含分析所用的表达矩阵、设置与复现记录，分享前请检查数据权限。本地工作台一次执行一项任务。只导入可信文件，计算时不要关闭启动窗口。</p>',
 '<h2>Explore the example</h2><p>The three tasks show precomputed results for the same synthetic cortical section. In Annotation, choose With labeled sections to open an additional example with three training sections and one query section. A dot shows the largest estimated fraction. The legend gives mean fractions across all spots in the section, not confidence scores. Click any spot to inspect it.</p><h2>Prepare inputs</h2><p>Use cells × genes for the reference and spots × genes for the query. Supply raw counts. H5AD defaults to layers[&quot;counts&quot;] or X, obs.cell_type and obsm[&quot;spatial&quot;]. CSV files use unique IDs in column one and gene names in the header. Supply id,cell_type and id,x,y as metadata, with section and n_cells where applicable. Visium requires filtered_feature_bc_matrix.h5 and the corresponding tissue positions file.</p><h2>Select a task before importing</h2><p>Choose settings, import both inputs, validate, then start. Run analysis reuses the current inputs. Changes do not affect past results. Annotation with cell labels alone can return a table without coordinates. Training on labeled sections requires at least two distinct donors, section and donor IDs and coordinates.</p><p>Recovery requires coordinates and per-spot cell counts or per-cell means. Without cell counts, select projection only. Genes missing from the panel can only be projected. Predictions are not independent observations.</p><h2>Compare methods</h2><p>Add controls under Methods. Compare opens completed results. Click any map to inspect the same spot in each panel. No accuracy ranking is inferred from predictions. Whole-gene prediction excludes the targets from the fit panel. Local recovery is compared only on measured genes.</p><h2>Time and progress</h2><p>After validation, review the expected runtime and expand the estimate for per-method times. Hide the dialog and click the header timer to reopen it. Estimates vary with load and training progress. Select Preview to inspect SpaAnno and completed methods while the other controls run. Only SpaAnno uses the selected device. Controls run sequentially on CPU.</p><h2>Export and repeat</h2><p>The image button saves the current view. A full bundle contains the analysis inputs, settings and replay instructions. Check data permissions before sharing. Run one job at a time. Only open trusted files and keep the launcher running during analysis.</p>')+
 '<h2>'+t('从文件夹开始','Start from a folder')+'</h2><p>'+t('点击导入数据，选择包含参考和空间矩阵的文件夹，或分别添加目录与压缩文件。检查自动匹配的标签和坐标，必要时在高级参数中修改。可设置质控阈值，并把已分割单细胞按切片聚成网格。出现移除、聚合或其他提示时，先核对预处理报告再开始计算。','Choose Import data and select a folder with reference and spatial data. Add separate folders or archives as needed. Review the inferred files, adjust fields or QC and optionally bin segmented cells per section. Review processing warnings before launching.')+'</p>'+
 '<div class="row">'+btn('inputs',t('下载示例数据','Sample inputs'),'save')+btn('demo',t('打开模拟示例','Open example'),'work','btn primary')+'</div></article>'
}
function exportForm(){
 dialog(t('导出结果','Export results'),'<p class="note">'+esc(title())+' · '+taskName(taskKey(r))+'</p>'+
 (snapshot()?'<p class="notice">'+t('当前为阶段结果。完整结果包在所有对照结束后提供。','Interim results. A full bundle is available after all controls finish.')+'</p>':dl('pack',t('完整结果包 · ZIP','Analysis bundle · ZIP'),t('含分析输入矩阵、全部预测、参数与复现记录。','Includes analysis inputs, predictions, settings and replay files.'),'box'))+
 dl('csv',isAnn()?t('细胞类型比例 · CSV','Fractions · CSV'):t('目标基因预测值 · CSV','Gene predictions · CSV'),t('包含所有切片，首列为点位 ID。','All sections, indexed by spot ID.'),'table')+
 (r.xy?dl('picture',t('当前空间图 · PNG','Map · PNG'),t('保留当前缩放、图层和圈选点位。','Includes the current zoom, layer and selected spot.'),'pic'):'')+
 '<p class="notice">'+t('完整包包含表达数据和样本标识，分享前请检查使用权限。','Full bundles contain expression data and sample IDs. Check data permissions before sharing.')+'</p>')
}
function decode(b64){let raw=atob(b64);let bytes=new Uint8Array(raw.length);for(let i=0;i<bytes.length;i++)bytes[i]=raw.charCodeAt(i);return new Blob([bytes])}
async function handle(a){
 let [key,arg]=a.split(':');
 if(key==='refine'&&!offline){window.open('/ui/refine.html?lang='+(en?'en':'zh')+'#'+encodeURIComponent(token),'_blank','noopener');return}
 if(['work','time','book'].includes(key)){page=key;show();return}
 if(key==='intake')return intakeAction(arg);
 if(key==='close'){modal.close();return}
 if(key==='lang'){en=!en;show();return}
 if(key==='demo'||key==='example')return loadResult(null,arg||'annotate');
 if(key==='advanced')return advanced();
 if(key==='applyAdvanced'){
   const next={...c};
   for(const el of modal.querySelectorAll('input,select')){
     const v=el.value.trim();
     if(!v||(el.id==='grid_width'&&!(Number(v)>0&&Number(v)<1e15))){$('advErr').textContent=t('请检查空字段和网格宽度。','Check the field names and grid width.');el.focus();return}
     next[el.id]=v;
   }
   c=next;modal.close();settings();notify(t('已保存到本次设置，下次计算时生效。','Settings saved for your next run.'));return
 }
 if(key==='choose'){
  if(catalogReady){
   dialog(t('检查本机环境','Checking local environment'),'<div class="loadbar"></div>');
   const sid=stageId;await catalogReady;if(sid!==stageId||!modal.open)return
  }
  return chooseMethods()
 }
 if(key==='clearMethods'||key==='selectMethods'){
    const mark=key==='selectMethods';
    for(const el of modal.querySelectorAll('input[type="checkbox"]:not(:disabled)'))el.checked=mark;
    if($('expectedBox'))$('expectedBox').hidden=!mark;
    return
 }
 if(key==='confirmMethods'){
  if($('expected_cells')&&modal.querySelector('input[value="Cell2location"]:checked')){
    let value=Number($('expected_cells').value);
    if(!(value>0&&value<1000000)){$('expected_cells').focus();$('expected_cells').setCustomValidity(t('请填写预期的每点细胞数。','Enter the expected cells per spot.'));$('expected_cells').reportValidity();return}
    c.expected_cells=value
  }
  c.controls=[...modal.querySelectorAll('input:checked:not(:disabled)')].map(e=>e.value);
  if($('nnls_protocol'))c.nnls_protocol=$('nnls_protocol').value;
  modal.close();settings();return
 }
 if(key==='runtime')return runtimeDialog();
 if(key==='compare')return compare();
 if(key==='savecomp')return saveCompare();
 if(key==='csvcomp')return saveCompareTable();
 if(key==='controlDemo'){modal.close();return loadResult(null,arg).then(()=>compare())}
 if(key==='citations'){const data=methodRows().map(m=>[m.name,m.version,m.citation,m.url,m.license,m.note_zh,m.note_en].join('\n')).join('\n\n');download(new Blob([data],{type:'text/plain;charset=utf-8'}),'catalog.txt');return}
 if(key==='task'){
 if(taskKey(c)===arg)return;
 if(!job){return loadResult(null,arg)}
 c.controls=[];c.task=arg==='annotate'?'annotate':'enhance';c.mode=arg==='annotate'?'reference':arg==='whole'?'projection':'counts';if(demo()&&!c.genes)c.genes=defaults().genes;settings();notify(t('左侧已切换任务，右侧保留上次结果。','Task changed. The last completed result remains on the right.'));return
 }
 if(key==='run'||key==='import'){
 if(offline)return previewNote();if(key==='import')return folderWelcome();return start(false)
 }
 if(key==='submit')return start(true);
 if(key==='partial'){
   modal.close();clearTimeout(watch);
   const j=await request('/job/'+arg+'/status');
   if(j.stage==='running')follow(j.id);
   return loadResult(j)
 }
 if(key==='begin'||key==='job'||key==='cancel'){
 if(key==='begin'&&inbox?.id===arg)stopImport();
 let action=key==='job'?'status':key==='begin'?'run':'cancel';
 track(await request('/job/'+arg+'/'+action,action==='status'?undefined:{}));return
 }
 if(key==='log'){download(await request('/job/'+arg+'/analysis.log',null,true),'analysis.log');return}
 if(key==='reset'){if(!job&&preset==='transfer')return loadResult(null,'transfer');c={ ...defaults(),task:c.task,mode:c.task==='annotate'?'reference':c.mode==='projection'?'projection':'counts',genes:!isAnn()?r.names.join(' '):defaults().genes};settings();notify(t('设置已重置，现有结果未变。','Settings reset. Results unchanged.'));return}
 if(key==='type'){
   if(layer==='dominant'){filter=filter===+arg?-1:+arg}
   else col=+arg;
   const pos=$('legend').querySelector('.legendlist').scrollTop;result();$('legend').querySelector('.legendlist').scrollTop=pos;return
 }
 if(key==='spot'){chosen=+arg;inspect();table();return}
 if(key==='layer'||key==='all'){if(layer==='dominant')col=filter>=0?filter:dominant[chosen];filter=-1;layer=arg||'dominant';result();return}
 if(key==='in'||key==='out')return adjust(key==='in'?1.25:.8);
 if(key==='fit'){zoom=1;dx=dy=0;paint();return}
 if(key==='full'){if(document.fullscreenElement)return document.exitFullscreen();return $('result').requestFullscreen()}
 if(key==='export')return exportForm();
 if(key==='picture'){picture();if(modal.open)modal.close();return}
 if(key==='inputs'||key==='pack'||key==='csv'){
   let inp=key==='inputs',filename=inp?'inputs.zip':key==='pack'?'results.zip':isAnn()?'fractions.csv':'enhanced.csv';
   let b=offline?decode(inp?(preset==='transfer'?DEMO.labeled:DEMO.inputs):DEMO[preset][key]):await request((inp||!job?'/demo/'+preset+'/':'/job/'+job.id+'/')+filename,null,true);
   download(b,(inp?'demo_':r.task+'_')+filename);if(modal.open)modal.close()
 }
}
$('lang').dataset.a='lang';
document.addEventListener('click',e=>{const b=e.target.closest('[data-a]');if(b&&!b.disabled)act(handle(b.dataset.a))});
document.addEventListener('input',e=>{const el=e.target;if(el.closest('#settings')&&el.id in c)c[el.id]=el.value});
document.addEventListener('change',e=>{
 let {id,value}=e.target;if(id==='mode'){
   c.controls=[];c.mode=value;if(value==='transfer')c.calibration='auto';
   if(!job&&value==='transfer'&&preset!=='transfer'){act(loadResult(null,'transfer'));return}
   if(!job&&value==='reference'&&preset==='transfer'){act(loadResult(null,'annotate'));return}
   if(!job&&value==='projection'&&preset!=='whole'){act(loadResult(null,'whole'));return}
   if(!job&&value!=='projection'&&preset==='whole'){act(loadResult(null,'enhance').then(()=>{c.mode=value;settings()}));return}
   settings()
 }
 if(id==='marker'||id==='focusMethod')renderCompare();
 if(id==='gene'){col=+value;if(proj())layer='projection';result()}
 if(id==='section'){section=value;resetSection();result()}
});

const groupName=g=>({annotate:t('细胞类型比例','Cell fractions'),transfer:t('标注切片训练','Training with labeled sections'),whole:t('整基因预测','Whole-gene prediction'),local:t('局部表达恢复','Local expression recovery')})[g];
const methodRows=()=>catalog.filter(m=>m.tasks.includes(group()));
function chooseMethods(){
 const list=methodRows(),ok=list.filter(m=>m.enabled),bad=list.filter(m=>!m.enabled),grp=group();
 const title=t('选择对照方法','Select controls');
 const row=m=>{
  let lock=m.id==='SpaAnno'||!m.enabled;let slow=['STdGCN','RCTD','ENVI','DestVI','Cell2location'].includes(m.id);
  return '<div class="method"><label><input type="checkbox" value="'+esc(m.id)+'" '+(lock?'disabled ':'')+((m.id==='SpaAnno'||c.controls.includes(m.id))?'checked ':'')+'><strong>'+esc(m.name)+'</strong><div class="space"></div><small>'+(!m.enabled?t('暂不可用','Unavailable'):m.id==='SpaAnno'?t('默认','Default'):slow?t('CPU · 耗时较长','CPU · slower'):'CPU')+'</small></label>'+
     '<div class="note">'+esc(m.enabled?t(m.requires_zh,m.requires_en):t(m.reason_zh,m.reason_en))+'</div>'+
     (m.id==='Cell2location'&&m.enabled&&!offline?'<div id="expectedBox" '+(c.controls.includes(m.id)?'':'hidden')+'>'+textField('expected_cells',t('每点预期细胞数（请根据切片填写）','Expected cells per spot'),c.expected_cells,'number')+'</div>':'')+
     '<details><summary>'+t('版本、引用与说明','Version, references and notes')+I('down')+'</summary><p>'+esc([m.version,m.license].join(' · '))+'</p><p>'+esc(m.citation)+'</p><p>'+esc(m.url)+'</p><p>'+esc(t(m.note_zh,m.note_en))+'</p></details></div>'
 };
 dialog(title,'<p class="row"><span class="badge">'+groupName(grp)+'</span>'+t('已接入 '+ok.length+' / '+list.length+' 种方法',ok.length+' / '+list.length+' methods connected')+'</p>'+
   '<p class="notice">'+(offline?t('离线预览只能查看已经算好的结果。本机工作台可按需勾选对照，分别计算。','Preview shows precomputed examples. Use the local app to run selected methods.'):t('SpaAnno 默认单独运行。所选对照使用同一输入，逐个在 CPU 上运行。','SpaAnno runs alone by default. Selected controls run separately on CPU with the same inputs.'))+'</p>'+
   '<div class="toolrow">'+(offline?'':btn('clearMethods',t('仅用 SpaAnno','SpaAnno only'),'','textbtn')+btn('selectMethods',t('选择可用对照','Select available'),'','textbtn'))+'</div>'+ok.map(row).join('')+(grp==='annotate'?option('nnls_protocol',t('NNLS 预处理（选中时生效）','NNLS preprocessing if selected'),[['imaging',t('成像 · 原始类型均值','Imaging · raw means')],['barcode',t('条码 · 类型与点位归一化','Barcode · normalized profiles')]]):'')+
   (bad.length?'<details><summary>'+t('其余方法及不可用原因','Other methods and requirements')+' ('+bad.length+') '+I('down')+'</summary>'+bad.map(row).join('')+'</details>':'')+
   '<div class="end">'+btn('citations',t('方法与引用','Citations'),'save')+(offline?btn('controlDemo:'+({annotate:'annotate',whole:'whole',local:'enhance',transfer:'transfer'})[grp],t('查看示例对比','Compare example'),'','btn primary'):btn('confirmMethods',t('应用选择','Apply'),'','btn primary'))+'</div>');
 modal.className='choose';
 if($('expectedBox')){
    modal.querySelector('input[value="Cell2location"]').onchange=e=>{$('expectedBox').hidden=!e.target.checked};
    $('expected_cells').step='any';$('expected_cells').oninput=e=>e.target.setCustomValidity('')
 }
 if(offline){modal.querySelectorAll('input,select').forEach(el=>el.disabled=true);modal.querySelectorAll('input').forEach(el=>el.checked=el.value==='SpaAnno'||(grp===comparison?.group&&comparison.methods.some(v=>v.id===el.value&&v.status==='ok')))}
}
let compareRows=[],compareMax=1,compareCol=0;
function runtimeDialog(){
  if(!job)return;
  const records=new Map((comparison?.methods||[]).map(m=>[m.id,m]));
  const rows=['SpaAnno',...(job.config.controls||[])];
  const time=s=>Number.isFinite(s)?duration(Math.max(Math.round(s),1)):'—';
  const previousSolo=job.seconds&&rows.length===1?job.seconds:null;
  const view=rows.map(id=>{
    const item=records.get(id),bad=item&&item.status!=='ok';
    const predicted=job.plan?.find(a=>a.id===id)?.seconds,actual=job.timings?.[id]??item?.elapsed_s??previousSolo;
    return '<tr><th scope="row">'+esc(methodName(id))+(bad?'<span class="badge attention">'+t('未通过','Failed')+'</span>':'')+'</th><td>'+time(predicted)+'</td><td>'+time(actual)+'</td></tr>'
  }).join('');
  dialog(t('运行用时','Runtime details'),'<p class="note">'+esc(job.title)+' · '+taskName(taskKey(job.config))+'</p><div class="notice numbers">'+
   line(t('输入检查','Validation'),time(job.check_seconds))+line(t('分析用时','Analysis'),time(job.seconds))+'</div>'+
   '<table class="runstats"><thead><tr><th>'+t('方法','Method')+'</th><th>'+t('预估','Estimate')+'</th><th>'+t('实际','Measured')+'</th></tr></thead><tbody>'+view+'</tbody></table>'+
   '<p class="note">'+t('分析用时包含载入和保存，不包含输入检查。每项用时取整到秒，旧记录没有分项数据时显示“—”。','Analysis includes startup and saving, excluding validation. Times are rounded to seconds. A dash indicates unavailable historical timings.')+'</p>'+
   (skippedCount(comparison?.methods)?'<p class="warn">'+t('打开「方法对比」查看未通过的原因。','Open Compare for details on failed methods.')+'</p>':''))
}
function compare(){
 if(!comparison)return;
 const initial=isAnn()?(layer==='dominant'?(filter<0?dominant[chosen]:filter):col):col;
 const n=comparison.names.indexOf(r.names[initial]);
 const options=comparison.names.map((s,i)=>[i,s]);
 const fails=comparison.methods.filter(m=>m.status!=='ok'),available=comparison.methods.filter(m=>m.status==='ok');
 const subset=available.length>1?select('focusMethod',[['*',t('全部方法','All methods')],...available.map(m=>[m.id,'SpaAnno + '+methodName(m.id)])],'*'):'';
 const unstable=available.filter(m=>m.unstable_sections?.some(s=>String(s)===String(section)||report.sections===1));
 dialog(t('同片方法对比','Compare methods'),'<div class="row comparenav">'+(snapshot()?'<span class="badge">'+t('阶段结果','Partial results')+'</span>':'')+'<span class="badge">'+groupName(comparison.group)+'</span>'+select('marker',options,Math.max(0,n))+subset+
 '<span class="note">'+esc(section)+' · '+fmt(indices.length)+t(' 个共同点位',' matched spots')+(demo()?t(' · 模拟示例',' · Simulation'):'')+'</span><div class="space"></div>'+
 btn('csvcomp',t('导出数值','Save CSV'),'table','btn','title="'+t('当前切片与所选方法，逐点导出 CSV','Download all spots for the selected methods and section')+'"')+(r.xy?btn('savecomp',t('导出对比图','Save maps'),'pic'):'')+'</div>'+(n<0?'<p class="notice">'+esc(r.names[initial])+t(' 在切片上没有实测值。当前显示下拉框中可比较的基因。',' is unmeasured. Showing the comparable gene in the selector.')+'</p>':'')+'<div id="compfoot"></div>'+unstable.map(m=>'<div class="warn">'+esc(methodName(m.id))+t(' 在该切片未达到稳态判据，请谨慎解读。',' did not reach the stability criterion for this section. Interpret with caution.')+'</div>').join('')+'<div id="compgrid"></div>'+ 
 fails.map(v=>'<div class="warn">'+esc(methodName(v.id))+' · '+(v.covered==null?t('未完成','Failed'):fmt(v.covered)+'/'+fmt(comparison.total))+' · '+esc(v.reason)+'</div>').join('')+
 (comparison.excluded.length?'<p class="note">'+t('整片未测，已排除出局部恢复对比的基因有 ','Unmeasured genes omitted from local comparisons. ')+esc(comparison.excluded.join(', '))+'</p>':'')+
 '<p class="note">'+(comparison.group==='local'?t('实测图展示保留的观测值。其余各图为相同遮蔽位置的恢复结果，统一使用每细胞分子数。','Observed shows held-out measurements. Predictions use the same masked positions. All maps show molecules per cell.'):t('同片、同点位、同色标。未提供真值，图中差异不能判定准确率。','Same section, spots and color scale. Without ground truth, differences do not establish accuracy.'))+'</p>');
 modal.className='comparison';
 renderCompare()
}
function renderCompare(){
 compareCol=+$('marker').value;const k=r.names.indexOf(comparison.names[compareCol]),n=comparison.group==='local';
 const focus=$('focusMethod')?.value||'*';
 const series=[...(n&&r.raw?[{name:t('实测表达','Observed'),v:r.raw.map(row=>row[k])}]:[]),{name:'SpaAnno',v:r.values.map(row=>row[k])},...comparison.methods.filter(m=>m.status==='ok').map(m=>({name:methodName(m.id),v:m.values.map(row=>row[compareCol])}))];
 compareRows=series.filter((s,i)=>i<(n&&r.raw?2:1)||focus==='*'||s.name===methodName(focus));
 // Keep the same scale when switching from all methods to a selected pair.
 compareMax=isAnn()?1:0;
 if(!isAnn())for(const s of series)for(const i of indices)compareMax=Math.max(compareMax,s.v[i]);
 $('compgrid').innerHTML=compareRows.map((s,i)=>'<article><div class="legendtitle"><h3>'+esc(s.name)+'</h3><small>'+fmt(indices.length)+' / '+fmt(indices.length)+'</small></div>'+(r.xy?'<canvas id="sub'+i+'"></canvas>':'')+'<div class="legendtitle"><span class="note">'+t('选中点位','Selected spot')+'</span><b id="current'+i+'"></b></div></article>').join('');
 $('compgrid').className=compareRows.length===1?'single':compareRows.length>=9?'many threeRows':compareRows.length>=7?'many':compareRows.length>=5?'several':'';
 $('marker').setAttribute('aria-label',isAnn()?t('细胞类型','Cell type'):t('目标基因','Gene'));
 if($('focusMethod'))$('focusMethod').setAttribute('aria-label',t('显示方法','Methods to display'));
 $('compfoot').innerHTML='<div><b id="compareID"></b>'+(r.xy?'<p class="note">'+t('点击任一图，同步查看同一位置','Click any map to inspect the same location')+'</p>':'<div>'+select('spotChoice',indices.map(i=>[i,r.ids[i]]),chosen)+'</div>')+'</div><div class="scale"><div class="ramp"></div><div class="legendtitle note"><span>0</span><span>'+ (isAnn()?t('细胞占比','Cell fraction'):t('每细胞分子数','Molecules per cell'))+'</span><span>'+(isAnn()?'100%':num(compareMax))+'</span></div></div>';
 if(!r.xy)$('spotChoice').onchange=e=>{chosen=+e.target.value;paintAll()};
 paintAll()
}
function paintAll(){
 $('compareID').textContent=r.ids[chosen];
 for(const [j,s] of compareRows.entries()){
   $('current'+j).textContent=isAnn()?pct(s.v[chosen]):num(s.v[chosen]);
   if(!r.xy)continue;
   const m=$('sub'+j),g=m.getContext('2d');
   m.width=1296;m.height=792;
   const f=Math.min(1240/(loc.w+loc.spacing*1.6),748/(loc.h+loc.spacing*1.6)),x=648-loc.cx*f,y=396-loc.cy*f,radius=Math.max(1.6,Math.min(38,loc.spacing*f*.47));
   for(const i of indices){const [u,v]=r.xy[i];g.fillStyle=shade(s.v[i]/(compareMax||1));g.beginPath();g.arc(x+f*u,y+f*v,radius,0,Math.PI*2);g.fill()}
   const [cx,cy]=r.xy[chosen];
   g.beginPath();g.arc(x+f*cx,y+f*cy,radius+3,0,Math.PI*2);g.lineWidth=9;g.strokeStyle='white';g.stroke();g.strokeStyle='#152544';g.lineWidth=4;g.stroke();
   m.onclick=e=>{let offset=m.getBoundingClientRect();let u=((e.clientX-offset.left)*m.width/offset.width-x)/f,v=((e.clientY-offset.top)*m.height/offset.height-y)/f;
    let best=Infinity;for(const i of indices){let dist=(r.xy[i][0]-u)**2+(r.xy[i][1]-v)**2;if(dist<best){chosen=i;best=dist}}
    if($('numbers'))inspect();if($('map'))paint();paintAll()
   }
 }
}
function saveCompareTable(){
 const name=comparison.names[compareCol],unit=isAnn()?'fraction':'molecules_per_cell';
 // Keep numerics numeric and guard untrusted text fields in spreadsheet applications.
 const cell=v=>{
   if(typeof v==='number')return String(v);
   let label=String(v??'');if(/^\s*[=+\-@＝＋－＠\t\r\n]/.test(label))label="'"+label;
   return '"'+label.replace(/"/g,'""')+'"'
 };
 const rows=[['spot_id','section',...(r.xy?['x','y']:[]),'task','feature','unit','example','stage',...compareRows.map((s,i)=>comparison.group==='local'&&i===0?'Observed':s.name)]];
 for(const i of indices)rows.push([r.ids[i],section,...(r.xy?r.xy[i]:[]),comparison.group,name,unit,demo()?'simulated':'user',snapshot()?'partial':'complete',...compareRows.map(s=>s.v[i])]);
 const csv='\uFEFF'+rows.map(row=>row.map(cell).join(',')).join('\r\n')+'\r\n';
 download(new Blob([csv],{type:'text/csv;charset=utf-8'}),'compare_'+comparison.group+'_'+String(name).replace(/[^\p{L}\d_.-]/gu,'_').slice(0,45)+'.csv')
}
function saveCompare(){
 let pic=document.createElement('canvas'),cols=compareRows.length>=7?4:compareRows.length>=5?3:Math.min(2,compareRows.length);
 pic.width=cols*1400;pic.height=200+Math.ceil(compareRows.length/cols)*910+150;
 let g=pic.getContext('2d');g.fillStyle='white';g.fillRect(0,0,pic.width,pic.height);
 const text=(str,x,y,size=40,w=1260)=>{g.fillStyle='#16243a';g.font='600 '+size+'px "Segoe UI", "Microsoft YaHei"';g.fillText(str,x,y,w)};
 text(groupName(comparison.group)+'   /   '+comparison.names[compareCol]+(demo()?t('    ·    模拟示例','    ·    Simulated'):'') ,55,78,55,pic.width-110);
 text(title()+(snapshot()?t('   ·   阶段结果','   ·   Partial'):'')+'   ·   '+section+'   ·   n = '+indices.length+'   ·   '+r.ids[chosen],55,155,36,pic.width-110);
 compareRows.forEach((s,i)=>{let x=i%cols*1400+50,y=200+Math.floor(i/cols)*910;text(s.name+'   ·   '+$('current'+i).textContent,x,y+56);g.drawImage($('sub'+i),x,y+78)});
 let y=pic.height-108;for(let i=0;i<640;i++){g.fillStyle=shade(i/639);g.fillRect(55+i,y,1,29)}
 text('0',55,y+76,31);text(isAnn()?'100%':num(compareMax),615,y+76,31);text(isAnn()?t('细胞占比','Cell fraction'):t('每细胞分子数','Molecules per cell'),766,y+36,36);
 pic.toBlob(b=>download(b,'comparison_'+comparison.group+'.png'))
}

async function boot(){
 try{catalog=offline?DEMO.catalog:await request('/api/registry')}
 catch(e){
   throw new Error(t('连接本地工作台失败。关闭旧版窗口，重新启动工作台后再试。','Unable to reach the local app. Close the old session and reopen the SpaAnno launcher.'))
 }
 await loadResult();
 if(!offline){
  catalogReady=request('/api/methods').then(rows=>{catalog=rows;catalogReady=null}).catch(e=>{catalogReady=null;catalog=catalog.map(m=>({...m,enabled:m.id==='SpaAnno',reason_zh:'环境检查失败，请重新打开。',reason_en:'Check failed. Relaunch.'}));notify(e.message)});
  const active=await request('/api/active');
  if(active.id){headerTime(active);follow(active.id)}
 }
}
act(boot())
})();
