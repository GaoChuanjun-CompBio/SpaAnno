"""Local estimates for a sequence of workers. Never reads prediction values."""
import json, time, math, threading, re, statistics as stats
from collections import deque
from pathlib import Path

def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def scale(c,r):
    return dict(mode=c['mode'],backend=r.get('backend',c.get('device','auto')),
                cells=int(r['cells']),spots=int(r['spots']),types=len(r['types']),shared=int(r['shared']),
                sections=int(r.get('sections',1)),targets=len(c.get('genes',[])),grid=c.get('grid_width',100))
def cost(m,x):
    # Cold-start priors for a Windows CPU. Timings replace priors when comparable runs exist.
    q=max(.05,x['spots']/1675);r=max(.05,x['cells']/480);s=x['sections']
    g=max(.05,x['shared']/215);k=max(.25,x['types']/6);t=max(.15,x['targets']/7)
    v=min(12,g)**.65; rows=max(.1,q/s); batch=r**.5
    if m=='SpaAnno':
        if x['mode']=='reference': return 5+8*(.28+.25*s+.15*batch+.16*v+.16*k)+q*v*.32
        if x['mode']=='transfer':return 8+29*(.45+.55*batch)*k**.35*v**.3+.7*q
        return 5+(4 if x['mode']=='projection' else 14)*(.15*s+.85*q)*(k**1.2)*(.5+.5*v)*(.75+.25*t)
    start={'Seurat':7,'RCTD':5,'dtangle':4,'Tangram':5,'SpaGE_SPRITE':6,
           'Cell2location':10,'DestVI':10,'STdGCN':8,'SpaIM':8,'ENVI':10}.get(m,4)
    grow={'Seurat':5*batch*v,'RCTD':175*rows*k**1.6*v+15*batch,'dtangle':1.6*batch*v,
           'Tangram':5*r*rows*v,'STdGCN':195*max(.2,k)*v,'Cell2location':2370*max(.13,rows)*v*k+50*batch,
           'DestVI':240*max(.2,rows)*v+55*r,'SpaGE':.5*rows*k*v,'SpaGE_SPRITE':1.5*rows*k*v,
           'SpaIM':8+10*rows*v,'ENVI':1260*max(.55,v)*(.88+.12*rows),'Grid_Ridge':.7*batch*v,'Grid_kNN':1.3*batch*v,
           'Grid_ExtraTrees':3*batch*v,'TunedRidge':2*rows*v**1.6*t**.35,
           'LocalRidge':1.5*rows*v**1.6*t**.35,'ExpressionKNN':1.4*rows**1.6*v,
           'SpatialKNN':.2*rows*t}.get(m,.5*rows*batch*k*v)
    return start+grow*s
def history(root):
    paths=list(root.glob('*/job.json'))
    for f in sorted(paths,key=lambda i:i.stat().st_mtime,reverse=True)[:60]:
        try:
            j=read(f)
            if j['stage']!='done':continue
            c=j['config'];x=j.get('size') or scale(c,read(f.parent/'report.json'))
            timings=j.get('timings',{})
            if not timings:
                meth=read(f.parent/'comparison_status.json')['methods'] if c.get('controls') else []
                timings={b['id']:b['elapsed_s'] for b in meth if b['status']=='ok'}
                timings['SpaAnno']=j['seconds']-sum(b['elapsed_s'] for b in meth)
            yield x,timings,j.get('check_seconds')
        except (OSError,KeyError,ValueError,TypeError):continue
def pressure(duration):
    # The two preflight processes have also paid the current import and disk cost.
    # Only use an approximate modifier. Capping it avoids scaling very large files twice.
    if not duration or duration<=0:return 1.
    return max(.85,min(5.5,(duration/7.5)**.95))
def plan(p,c,r,check_seconds=None):
    x=scale(c,r);rows=list(history(p.parent));out=[]
    if check_seconds is None and (p/'job.json').exists():check_seconds=read(p/'job.json').get('check_seconds')
    load=pressure(check_seconds)
    if x['spots']*x['shared']>12_000_000:load=min(1.6,load)
    for method in ['SpaAnno',*c.get('controls',[])]:
        obs=[];base=cost(method,x)
        for old,d,check in rows:
            if not d.get(method) or d[method]<.1 or old['mode']!=x['mode']:continue
            if method=='SpaAnno' and old['backend']!=x['backend']:continue
            if any(max(x[k],old[k],1)>2*max(min(x[k],old[k]),1) for k in ('cells','spots','shared','sections','types','targets')):continue
            ratio=load/pressure(check)
            obs.append(d[method]*base/cost(method,old)*max(.42,min(2.8,ratio**.85)))
        power=.28 if method in ('ENVI','STdGCN','DestVI','Cell2location','RCTD') else 1.
        est=stats.median(obs[:9]) if obs else base*load**power
        out.append(dict(id=method,seconds=round(max(.5,est),2),samples=min(len(obs),9)))
    return {'size':x,'plan':out}
def probe(p):
    size=sum(v.stat().st_size for v in p.iterdir() if v.suffix in ('.h5','.h5ad','.csv') and v.is_file())
    times=[v for _,_,v in history(p.parent) if v and v>0]
    n=min(4,len(times));est=stats.median(times[:n]) if n else 9
    return [dict(id='check',seconds=min(est,75)+size/30000000,samples=n)]
def phase(p,kind):
    if kind=='check':
        step=(p/'report.json').exists()
        return {'zh':'正在检查运行环境和可选方法' if step else '正在读取矩阵、标签和坐标',
                'en':'Checking the runtime and optional controls' if step else 'Reading matrices, labels and coordinates'}
    if kind!='SpaAnno':return None
    try:
        with (p/'analysis.log').open('rb') as f:
            f.seek(max(0,f.seek(0,2)-1536))
            log=f.read().decode('utf8','ignore')
    except OSError:return None
    epochs=re.findall(r'(?m)^Epoch (\d+)\s*\|',log)
    if epochs and 'Restored best model' not in log and '正在保存结果' not in log:
        number=int(epochs[-1])
        return dict(zh=f'正在训练参考模型，已记录第 {number} 轮',en=f'Training reference model · logged epoch {number}')
    for phrase,zh,en in [('正在保存结果','正在保存结果和复现记录','Writing results and provenance'),
                         ('正在核对点位','正在核对点位和计算结果','Verifying outputs and spot IDs'),
                         ('正在运行细胞','正在估计细胞类型比例','Estimating cell fractions'),
                         ('正在运行','正在计算目标基因表达','Computing target gene expression'),
                         ('正在加载','正在载入模型并检查输入','Loading SpaAnno and checking inputs')]:
        if phrase in log:return {'zh':zh,'en':en}
    return {'zh':'正在准备计算环境','en':'Preparing the runtime'}
_visits={}
_sample_lock=threading.Lock()
def live_seconds(file,j,detail,frac,used,now):
    """Prefer measured epoch intervals to startup time extrapolated across training."""
    updated=file.stat().st_mtime
    stage=detail.get('en','').split(' · ')[-1]
    if '/' not in stage or not any(ch.isdigit() for ch in stage):return None
    key=(str(file),j.get('method_at'),stage.rsplit(' ',1)[0])
    with _sample_lock:
        if len(_visits)>80:_visits.pop(next(iter(_visits)))
        group=_visits.setdefault(key,deque(maxlen=12))
        if group and frac<group[-1][1]:group.clear()
        if not group or frac>group[-1][1]:group.append((updated,frac))
        a,b=group[0],group[-1]
    if b[1]-a[1]<.00001 or b[0]-a[0]<.8:return None
    seconds=(b[0]-a[0])/(b[1]-a[1])
    if not math.isfinite(seconds) or seconds<=0:return None
    # Do not count unreported epochs as completed. Retain an export allowance.
    return used + (1-frac)*seconds + 3

def progress(p,j,now=None):
    now=time.time() if now is None else now
    stage=j['stage'];plan=j.get('plan',[])
    if stage not in ('ready','running','checking') or not plan:return
    start=j.get('phase_at',now);elapsed=0 if stage=='ready' else max(0,now-start)
    index=next((i for i,a in enumerate(plan) if a['id']==j.get('method')),0)
    curr=plan[index];used=0 if stage=='ready' else max(0,now-j.get('method_at',start))
    eta=curr['seconds'];live=False;detail=None if stage=='ready' else phase(p,curr['id'])
    if stage=='running' and curr['id']!='SpaAnno':
        try:
            file=p/'comparisons'/curr['id']/'progress.json'
            detail=read(file)
            frac=float(detail['fraction'])
            if 0.005<frac<1 and used>3:
                measured=live_seconds(file,j,detail,frac,used,now)
                if measured is not None:
                    eta=measured;live=True
                elif frac>=.025 and '/' in detail.get('en','').split(' · ')[-1]:
                    eta=.65*eta+.35*used/frac
        except (ValueError,OSError,KeyError,TypeError):detail=None
    late=used>eta*1.3 and not live
    if late and detail and detail.get('en','').startswith(('Writing results','Verifying outputs')):
        eta=used+4;late=False
    left=max(eta-used, 1. if live else max(min(eta*.16,10), min(used*.08,20)))
    pending=plan[index+1:];med=left+sum(x['seconds'] for x in pending)
    def bounds(value,item,live=False):
        if live and item['id'] in ('Cell2location','STdGCN'):return value*.48,value*1.28
        if live or item['samples']>=2:return value*.78,value*1.35
        if item['samples'] or item['id'] in ('SpaAnno','check','NNLS','Ridge','KNN15','SpaGE','ExpressionKNN','LocalRidge','SpatialKNN'):return value*.6,value*1.75
        return value*.4,value*2.5
    low,high=bounds(left,curr,live)
    for m in pending:
        lo,hi=bounds(m['seconds'],m);low+=lo;high+=hi
    return dict(elapsed=int(elapsed),low=max(1,math.floor(low)),high=max(2,math.ceil(high)),
                early_stop=curr['id'] in ('Cell2location','STdGCN'),overdue=late,method=curr['id'],index=index+1,total=len(plan),
                from_history=sum(bool(i['samples']) for i in plan),initial_seconds=round(curr['seconds']),live=live,detail=detail,
                fraction=min(.98,elapsed/(elapsed+med)))
