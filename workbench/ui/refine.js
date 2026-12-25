(()=>{
'use strict';
const $=id=>document.getElementById(id), token=location.hash.slice(1)||sessionStorage.getItem('spaanno');
if(token)sessionStorage.setItem('spaanno',token);
history.replaceState(null,'',location.pathname+location.search);
let en=new URLSearchParams(location.search).get('lang')==='en',picked=[],result,points=[],busy=false,request=0;
const t=(zh,us)=>en?us:zh, fmt=x=>Number(x.toPrecision(4)).toString(),set=(id,x)=>$(id).textContent=x;
const names=['counts.csv','coords.csv','projection.csv','observed.csv','mask.csv'];
const ready=()=>picked.length===4&&names.slice(0,3).every(n=>picked.some(f=>f.name===n));
function list(){
 const rows=names.slice(0,3).concat(picked.find(f=>names.slice(3).includes(f.name))?.name||t('observed.csv 或 mask.csv','observed.csv or mask.csv'));
 $('check').replaceChildren(...rows.map(name=>{const d=document.createElement('div');d.textContent=name;if(picked.some(f=>f.name===name))d.className='done';return d}));
 $('go').disabled=busy||!ready();
}
function words(){
 document.documentElement.lang=en?'en':'zh-CN';
 const labels={
 path:['空间表达恢复','Local recovery'],lang:['EN','中文'],local:['仅在本机运行','Local only'],
 title:['校正已有的空间表达预测','Refine an existing expression map'],
 lead:['用同一切片上的实测值校正缺测点，保留原始预测供比较。','Use measurements from the same section to update missing sites. Compare with the original map.'],
 inputs:['输入文件','Input files'],choose:['选择四个 CSV 文件','Select four CSV files'],drophelp:['也可拖到这里 · UTF-8','or drop them here · UTF-8'],
 go:['校正缺测点','Refine missing sites'],sample:['运行示例','Run example'],startdemo:['使用合成数据试一试','Try synthetic data'],
 start:['比较校正前后的预测','Compare the two maps'],
 about:['选择基因与切片，在同一色标下查看原始预测、校正结果和变化量。每个待校正基因在相应切片中至少需要 3 个实测点。','Select a gene and a section to compare the two maps on a common scale. Each target needs at least three measured sites in its section.'],
 guide:['如何准备文件','Prepare the files'],caption:['空间分布','Spatial maps'],demo:['合成示例','Synthetic data'],
 example:['下载示例输入','Example inputs'],lbls:['切片','Section'],lblg:['基因','Gene'],before:['原始预测','Original'],after:['校正后','Corrected'],delta:['校正后 − 原始预测','Change'],
 key:['彩色点为待预测位置，灰点为实测位置。前两图共用色标。变化图中橙色表示上升，蓝色表示下降。','Coloured dots are prediction sites. Grey dots are measured sites. Both maps share a scale. Orange indicates increases and blue indicates decreases.'],
 download:['下载结果','Download results'],save:['保存当前图','Save view'],replay:['含输入的复算包','Include inputs for replay'],
 privacy:['数据保存在本机工作目录的 refinements 下。复算包内含原始输入，请妥善保管。','Files stay in the local refinements directory. The replay package includes your input data. Keep it private.']};
 for(const [key,values] of Object.entries(labels))set(key,t(...values));
 document.title='SpaAnno · '+$('title').textContent;
 $('help').replaceChildren(...[
 ['每张表的首列均为 site，点位编号一一对应。不同切片使用不同编号。','Start every file with site. Use unique IDs across sections and the same IDs in each file.'],
 ['coords.csv 包含 x、y 及可选的 section。坐标单位相同。可选 role 列用 use 或 buffer 标记。','coords.csv needs x and y in the same units. Optional columns are section and role (use or buffer).'],
 ['projection.csv 填各点位的原始预测。首行写目标基因名，使用与实测值相同的非负线性尺度。','projection.csv contains original predictions at all sites. Name columns by target gene. Use the same nonnegative linear scale as the measurements.'],
 ['方案一：counts.csv 只放非目标基因计数。observed.csv 只放目标基因实测值，缺测和缓冲区留空，0 表示实测为零。','Option A. counts.csv contains only non-target counts. In observed.csv leave missing targets and buffers blank. A zero is measured.'],
 ['方案二：counts.csv 含目标基因。mask.csv 逐点逐基因用 1 标记实测值，用 0 标记待预测或缓冲位置。','Option B. Include targets in counts.csv. In mask.csv use 1 for a measured value and 0 for a prediction or buffer site.'],
 ['每次只选择一种方案。请勿把待预测点的目标基因实测值用于生成原始预测。大文件请使用命令行。','Choose one option. Keep held values out of the original predictions. Use the CLI for larger files.']
 ].map(v=>{const p=document.createElement('p');p.textContent=t(...v);return p}));
 list();if(points.length)draw();
}
function note(s,bad=false){set('notice',s);$('notice').className=bad?'err':''}
function lock(v){busy=v;for(const id of ['files','sample','startdemo','gene','section','download','save','replay','example'])$(id).disabled=v;list()}
function choose(files){
 if(busy)return;
 picked=Array.from(files);if(picked.some(f=>!names.includes(f.name))||new Set(picked.map(f=>f.name)).size!==picked.length)picked=[];
 list();note(ready()?'':t('请同时选择四份文件，文件名见上方。','Select all four files with the names shown.'),!ready());
}
async function api(path,payload){
 const args={headers:{'X-SpaAnno':token||''}};
 if(payload){args.method='POST';args.headers['Content-Type']='application/json';args.body=JSON.stringify(payload)}
 const res=await fetch(path,args);
 if(!res.ok){let msg=(await res.json().catch(()=>({}))).error||res.status;
 if(!en){const translations=[['need at least 3','该基因在切片上的实测点不足 3 个。'],['Duplicate coordinates','同一切片内存在重复坐标。'],['site IDs','请核对各文件的点位编号。'],['No sites','未发现需要校正的缺测点。'],['Target gene in fit','请从 counts.csv 移除目标基因，或使用 mask.csv。'],['Target genes must','目标基因名与预测表不一致。'],['Buffer sites','缓冲区不能填入实测值。'],['Missing measurement','标为实测的位置缺少表达值。']];for(const [key,v] of translations)if(String(msg).includes(key))msg=v+' '+msg}
 throw new Error(msg)}
 return payload?res.json():res.blob()
}
function options(id,items){$(id).replaceChildren(...Array.from(new Set(items),x=>new Option(x,x)))}
function genes(){options('gene',result.report.groups.filter(g=>g.section===$('section').value).flatMap(g=>g.genes))}
async function preview(){
 const id=++request;
 const data=await api('/api/refine/preview',{key:result.key,section:$('section').value,gene:$('gene').value});
 if(id!==request)return;
 points=data.points;draw();
 $('intro').hidden=true;$('results').hidden=false;
}
async function run(demo){
 lock(true);note(t('正在读取输入并校正…','Reading inputs and applying the update…'));
 try{
 const payload={demo};
 if(!demo){
 if(picked.reduce((n,f)=>n+f.size,0)>60*1024*1024)throw new Error(t('超过 60 MiB，请使用命令行。','Over 60 MiB. Use the CLI.'));
 payload.files={};for(const f of picked)payload.files[f.name]=new TextDecoder('utf-8',{fatal:true}).decode(await f.arrayBuffer());
 }
 result=await api('/api/refine',payload);$('results').hidden=true;$('intro').hidden=false;
 options('section',result.report.groups.map(g=>g.section));genes();
 $('demo').hidden=$('example').hidden=!demo;
 await preview();
 note(t('已校正 '+result.report.updated_entries+' 个表达值。','Updated '+result.report.updated_entries+' entries.'));
 }catch(e){note(e.message,true);$('format').open=true}finally{lock(false)}
}
const maps=['a','b','c'],colours=[[231,241,247],[83,181,193],[28,102,150],[45,33,93]],div=[[34,101,154],[244,241,233],[176,77,40]];
function colour(t,stops){
 const v=Math.max(0,Math.min(1,t))*(stops.length-1),i=Math.min(stops.length-2,Math.floor(v));
 return 'rgb('+stops[i].map((n,k)=>Math.round(n+(stops[i+1][k]-n)*(v-i))).join(',')+')'
}
let nodes=[],limit=0,change=0;
function draw(){
 let x0=Infinity,y0=Infinity,x1=-Infinity,y1=-Infinity,n=0,m=0;
 limit=change=0;
 for(const [,x,y,p,a,,buf] of points){
 if(buf)continue;
 x0=Math.min(x,x0);x1=Math.max(x,x1);y0=Math.min(y,y0);y1=Math.max(y,y1);
 if(a===null){m++;continue}n++;limit=Math.max(limit,p,a);change=Math.max(change,Math.abs(a-p));
 }
 const factor=Math.min(630/Math.max(x1-x0,1e-12),540/Math.max(y1-y0,1e-12)),r=Math.max(1.3,Math.min(21,180/Math.sqrt(n+m)));
 nodes=points.filter(v=>!v[6]).map(v=>[350+(v[1]-(x1+x0)/2)*factor,305+(v[2]-(y1+y0)/2)*factor,v]);
 for(let k=0;k<3;k++){
 const ctx=$(maps[k]).getContext('2d');ctx.clearRect(0,0,700,610);
 for(const [x,y,[,,,p,a]] of nodes){
 ctx.fillStyle=a===null?'#d8dfe6':k===2?colour(.5+.5*(a-p)/(change||1),div):colour((k?a:p)/(limit||1),colours);
 ctx.beginPath();ctx.arc(x,y,a===null?r*.66:r,0,Math.PI*2);ctx.fill();
 }}
 set('count',t(n+' 个预测点 · '+m+' 个实测点',n+' predicted · '+m+' measured'));
 set('upper',fmt(limit));set('low',fmt(-change));set('high',fmt(change));
 set('tip',t('移至图中点位查看表达量。','Point to a site to inspect its values.'));
}
for(const id of maps)$(id).onpointermove=e=>{
 const rect=$(id).getBoundingClientRect(),x=(e.clientX-rect.left)*700/rect.width,y=(e.clientY-rect.top)*610/rect.height;
 let best=42**2,v;
 for(const [a,b,u] of nodes){const d=(a-x)**2+(b-y)**2;if(d<best){best=d;v=u}}
 if(!v)return;
 const [label,,,p,a,measured]=v;
 set('tip',label+'   ·   '+(a===null?t('实测值 ','Measured ')+fmt(measured):fmt(p)+' → '+fmt(a)+'    Δ '+fmt(a-p)));
};
function take(blob,name){const link=document.createElement('a');link.href=URL.createObjectURL(blob);link.download=name;link.click();setTimeout(()=>URL.revokeObjectURL(link.href),30000)}
$('save').onclick=()=>{
 const out=document.createElement('canvas');out.width=2240;out.height=910;
 const c=out.getContext('2d');c.fillStyle='white';c.fillRect(0,0,out.width,out.height);c.fillStyle='#19314b';c.font='bold 36px Arial';
 c.fillText('SpaAnno   /   '+$('section').value+'   /   '+$('gene').value+ (result.demo?'   ·   '+$('demo').textContent:''),42,54,2140);
 c.textAlign='center';c.font='29px Arial';
 for(let i=0;i<3;i++){
 const x=32+i*738;
 c.fillStyle='#19314b';c.fillText($(['before','after','delta'][i]).textContent,x+350,120);
 c.drawImage($(maps[i]),x,133);
 for(let j=0;j<400;j++){c.fillStyle=colour(j/399,i<2?colours:div);c.fillRect(x+150+j,752,1,18)}
 c.fillStyle='#234268';c.fillText(i<2?'0':fmt(-change),x+150,810);c.fillText(fmt(i<2?limit:change),x+550,810)
 }
 c.font='25px Arial';c.fillText($('key').textContent,1120,874,2170);
 out.toBlob(b=>take(b,'SpaAnno_maps.png'))
};
for(const name of ['download','replay','example'])$(name).onclick=async()=>{
 const kind=name==='download'?'results':name;
 try{take(await api('/refine/'+result.key+'/'+kind+'.zip'),'SpaAnno_'+kind+'.zip')}catch(e){note(e.message,true)}
};
for(const id of ['gene','section'])$(id).onchange=async()=>{lock(true);try{if(id==='section')genes();await preview()}catch(e){$('results').hidden=true;$('intro').hidden=false;note(e.message,true)}finally{lock(false)}};
$('lang').onclick=()=>{en=!en;words();if(!$('notice').className)note('')};
$('files').onchange=e=>choose(e.target.files);
$('drop').tabIndex=0;$('drop').onkeydown=e=>{if([' ','Enter'].includes(e.key)){e.preventDefault();$('files').click()}};
$('drop').ondragover=e=>{e.preventDefault();$('drop').classList.add('over')};$('drop').ondragleave=()=>$('drop').classList.remove('over');
$('drop').ondrop=e=>{e.preventDefault();$('drop').classList.remove('over');choose(e.dataTransfer.files)};
$('sample').onclick=$('startdemo').onclick=()=>run(true);$('go').onclick=()=>run(false);
words();
})();
