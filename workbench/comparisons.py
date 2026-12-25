"""Registry, preflight, isolated control runners and strict cross-method alignment."""
import os,sys,json,math,shutil,hashlib,time
from pathlib import Path
from importlib import util,metadata
from spage_control import available as spage_ok
from method_env import issues,python,related
ROOT=Path(__file__).resolve().parent
GROUPS={'reference':'annotate','transfer':'transfer','projection':'whole','counts':'local','percell':'local'}
RUNNERS={'NNLS':('annotate','baselines.py'),'KNN15':('annotate','baselines.py'),'Ridge':('annotate','baselines.py'),
         'SpatialKNN':('local','local_controls.py'),'ExpressionKNN':('local','local_controls.py'),
         'TunedRidge':('local','local_controls.py'),'LocalRidge':('local','local_controls.py'),'SpaGE':('whole','spage_control.py')}
RUNNERS.update({
    'Cell2location':('annotate','models_control.py'),'DestVI':('annotate','models_control.py'),
    'Tangram':('annotate,whole','models_control.py'),'Seurat':('annotate,whole','r_control.py'),
    'dtangle':('annotate','r_control.py'),'RCTD':('annotate','r_control.py'),
    'Grid_Ridge':('transfer','grid_control.py'),'Grid_kNN':('transfer','grid_control.py'),
    'Grid_ExtraTrees':('transfer','grid_control.py'),'STdGCN':('annotate','graph_control.py'),
    'SpaGE_SPRITE':('whole','modern_control.py'),'SpaIM':('whole','modern_control.py'),'ENVI':('whole','modern_control.py')})
def get(f):return json.loads(f.read_text(encoding='utf-8-sig'))
def put(f,v):f.write_text(json.dumps(v,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf-8')
def catalog(keys=None):
    rows=[m for m in get(ROOT/'catalog.json') if keys is None or m['id'] in keys]
    libs=['anndata','sklearn','numpy','pandas','scipy','torch','scanpy','h5py','threadpoolctl']
    missing=[k for k in libs if not util.find_spec(k)]
    for row in rows:
        key=row['id']
        adapter=key=='SpaAnno' or (key in RUNNERS and (ROOT/RUNNERS[key][1]).is_file())
        if not adapter:
            zh='仅列出文献方法，尚无通过本界面验收的适配器。';en='Catalog only. No validated adapter in this build.'
        elif missing:
            zh='缺少本机依赖，请按安装说明配置。';en='Set up the local environment. Missing packages: '
            zh+=', '.join(missing);en+=', '.join(missing)
        elif key=='SpaGE' and not spage_ok():
            zh='缺少已校验的 SpaGE 可选包。请解压至与 SpaAnno 并列的 optional 文件夹。';en='Install the matching optional/SpaGE package next to SpaAnno.'
        else:zh,en=issues(key)
        row.update(enabled=not zh,reason_zh=zh,reason_en=en)
    return rows
def validate(cfg):
    keys=cfg.get('controls',[])
    if not isinstance(keys,list) or any(k not in RUNNERS or GROUPS[cfg['mode']] not in RUNNERS[k][0].split(',') for k in keys) or len(set(keys))!=len(keys):
        raise ValueError('当前任务不支持该对照组合。')
    if cfg.get('nnls_protocol','imaging') not in ('barcode','imaging'):raise ValueError('未知 NNLS 模式。')
    if 'Cell2location' in keys and (type(cfg.get('expected_cells',30)) not in (int,float) or not 0<cfg.get('expected_cells',30)<1e6):
        raise ValueError('请填写每点预期细胞数，须为正数。')
    for row in catalog(['SpaAnno',*keys]):
        if row['id'] in ['SpaAnno',*keys] and not row['enabled']:raise ValueError(row['reason_zh'])
def available_memory():
    try:
        import psutil
        return psutil.virtual_memory().available
    except (ImportError,OSError,AttributeError):pass
    if os.name=='nt':
        import ctypes
        class Info(ctypes.Structure):
            _fields_=[('size',ctypes.c_uint32),('load',ctypes.c_uint32),
                      ('total',ctypes.c_uint64),('available',ctypes.c_uint64),('unused',ctypes.c_uint64*5)]
        m=Info()
        m.size=ctypes.sizeof(m)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):return m.available
    try:return os.sysconf('SC_AVPHYS_PAGES')*os.sysconf('SC_PAGE_SIZE')
    except (AttributeError,ValueError,OSError):return None

def preflight(p):
    import numpy as np
    import anndata as ad
    import h5py
    import spaanno.devices as devices
    c=get(p/'config.json');rep=get(p/'report.json')
    validate(c)
    available=devices.inspect_devices()
    key=c.get('device','auto');actual=available['auto'] if key=='auto' else key
    if not available[actual]['usable']:raise ValueError(f'{key} 不可用。请选择自动或 CPU。')
    rep.update(backend=actual,backend_options={k:bool(available[k]['usable']) for k in ('cpu','cuda','directml')})
    with h5py.File(p/'query.h5ad') as f:
        qobs=ad.io.read_elem(f['obs'])
    counts=qobs['section'].astype(str).value_counts() if 'section' in qobs else [rep['spots']]
    rep['effective_non_target']=rep['shared']-sum(bool(v['measured']) for v in rep['genes'])
    keys=set(c['controls'])
    if keys & {'STdGCN','RCTD'} and not rep['spatial']:raise ValueError('STdGCN 和 RCTD 需要每个点的坐标。请补充坐标表或取消该对照。')
    if 'STdGCN' in keys:
        if min(counts)<28 or len(rep['types'])<3 or min(rep['types'].values())<10:
            raise ValueError('STdGCN 要求每片至少 28 个点、至少 3 个类型、每类至少 10 个参考细胞。')
    if 'Seurat' in keys and (min(counts)<4 or rep['effective_non_target']<4):raise ValueError('Seurat 至少需要 4 个非目标基因及每片 4 个点。')
    if 'Cell2location' in keys:
        rep['warnings'].append('Cell2location 每点预期细胞数设为 '+str(c.get('expected_cells',30))+'。运行前请确认适合本切片。')
    if 'SpaGE_SPRITE' in keys and (min(counts)<10 or rep['effective_non_target']<10):raise ValueError('SpaGE + SPRITE 每片需要至少 10 个点和 10 个拟合基因。')
    if 'ENVI' in keys and min(counts)<3:raise ValueError('ENVI 每张切片至少需要 3 个点。')
    if keys & {'ENVI','SpaGE_SPRITE','STdGCN'}:
        n=max(counts);g=rep['shared'];b=(n**2*56 if 'SpaGE_SPRITE' in keys else 0)
        if 'STdGCN' in keys:b=max(b,(30000+rep['cells']+n)*g*40+n**2*20)
        if 'ENVI' in keys:b=max(b,n*64*64*24)
        available=available_memory()
        if available and b>available*.75:
            raise ValueError(f'建图估算需 {b/2**30:.1f} GiB，可用 {available/2**30:.1f} GiB。请按切片拆分或取消相应对照。')
        if not available:rep['warnings'].append('无法判断可用主机内存。大型建图请先确认所需资源。')
    if keys & {'SpaGE','SpaGE_SPRITE'}:
        if min(counts)<3 or sum(min(12,n) for n in rep['types'].values())<50 or rep['effective_non_target']<5:
            raise ValueError('SpaGE 需每片至少 3 个点、每类最多取 12 个后共至少 50 个参考细胞，且非恒定拟合基因至少 5 个。请检查输入或取消 SpaGE。')
        rep['warnings'].append('SpaGE 和 SpaAnno 使用相同的参考细胞与非目标面板。SpaGE 会剔除恒定特征。')
    if c['controls'] and GROUPS[c['mode']]=='local':
        missing=[v['name'] for v in rep['genes'] if not v['measured']]
        if len(missing)==len(rep['genes']):raise ValueError('局部对照至少需要一个已测目标。整列未测时请选择整基因预测。')
        if missing:rep['warnings'].append('局部对照仅比较已测基因。排除 '+', '.join(missing[:20]))
    put(p/'report.json',rep)
def aligned(anchor,b,expected):
    if any(anchor[k]!=b[k] for k in ['task','mode','units']):raise ValueError('任务、模式或表达单位不一致，不能比较。')
    if len(b['ids'])!=len(set(b['ids'])) or len(b['names'])!=len(set(b['names'])):raise ValueError('重复的点位或输出标签。')
    lookup={s:i for i,s in enumerate(b['ids'])};cols={s:i for i,s in enumerate(b['names'])}
    if set(cols)!=set(expected):raise ValueError('可比较的细胞类型或目标基因不一致。')
    if set(lookup)!=set(anchor['ids']):raise ValueError('点位不齐，未以零填充。')
    fc=anchor['detail'].get('reconstruction_fold');bc=b['detail'].get('reconstruction_fold')
    if anchor['mode'] in ('counts','percell') and (fc is None or bc is None):raise ValueError('缺少遮蔽折号。')
    arr=[]
    for i,k in enumerate(anchor['ids']):
        j=lookup[k]
        if b['sections'][j]!=anchor['sections'][i] or ((anchor['xy'] is None)!=(b['xy'] is None)) or (anchor['xy'] and b['xy'][j]!=anchor['xy'][i]):raise ValueError('同名点位对应的切片或坐标不一致。')
        if fc is not None and bc is not None and str(fc[i])!=str(bc[j]):raise ValueError('遮蔽点与对照折号不一致。')
        row=[b['values'][j][cols[g]] for g in expected]
        if not all(math.isfinite(v) and v>=0 for v in row):raise ValueError('有缺失或非法值。')
        if b['units']=='fraction' and abs(sum(row)-1)>1e-6:raise ValueError('比例和不为 1。')
        arr.append(row)
    return arr
def partial(p,rows):
    """Return only completed aligned controls. Never read an active worker's temporary file."""
    anchor=get(p/'result.json')
    group=GROUPS[anchor['mode']]
    targets=anchor['names'] if group!='local' else [v['name'] for v in get(p/'report.json')['genes'] if v['measured']]
    out=dict(group=group,names=targets,units=anchor['units'],methods=[],total=len(anchor['ids']),
             excluded=[g for g in anchor['names'] if g not in targets])
    for saved in rows:
        row=dict(saved)
        if row['id'] not in RUNNERS:raise ValueError('Unknown control')
        if row['status']=='ok':
            item=get(p/'comparisons'/row['id']/'result.json')
            if item.get('method')!=row['id']:raise ValueError('方法标识有误。')
            row.update(values=aligned(anchor,item,targets))
        out['methods'].append(row)
    return out

def run_controls(p,invoke,progress=lambda k:None,publish=lambda rows:None):
    cfg=get(p/'config.json');rep=get(p/'report.json')
    ids=cfg.get('controls',[])
    rows=catalog(['SpaAnno',*ids])
    put(p/'methods.json',rows)
    (p/'citations.txt').write_text('\n\n'.join('\n'.join(str(r.get(k,'')) for k in ('name','version','citation','url','license','note_zh','note_en')) for r in rows),encoding='utf-8')
    if not ids:return
    anchor=get(p/'result.json')
    targets=anchor['names'] if GROUPS[cfg['mode']]!='local' else [v['name'] for v in rep['genes'] if v['measured']]
    out=dict(group=GROUPS[cfg['mode']],names=targets,units=anchor['units'],methods=[],total=len(anchor['ids']),excluded=[g for g in anchor['names'] if g not in targets])
    for k in ids:
        progress(k);start=time.monotonic()
        d=p/'comparisons'/k;d.mkdir(exist_ok=True,parents=True)
        row={'id':k,'status':'failed','covered':None}
        try:
            for n in ('query.h5ad','reference.h5ad','report.json'):
                try:os.link(p/n,d/n)
                except OSError:shutil.copy2(p/n,d/n)
            child={**cfg,'controls':[],'device':'cpu'}
            if out['group']=='local':child['genes']=targets
            put(d/'config.json',child)
            code=invoke(d,RUNNERS[k][1],k)
            if code:raise ValueError((d/'error.txt').read_text(encoding='utf8')[:450] if (d/'error.txt').is_file() else '对照失败，详见 analysis.log。')
            b=get(d/'result.json')
            row.update(covered=len(set(anchor['ids']).intersection(b['ids'])),device=b['device'])
            if b.get('method')!=k:raise ValueError('方法名不符。')
            row.update(values=aligned(anchor,b,targets),status='ok')
        except InterruptedError:raise
        except Exception as ex:row['reason']=str(ex)[:600]
        row['elapsed_s']=round(time.monotonic()-start,2)
        row['adapter_sha256']=hashlib.sha256((ROOT/RUNNERS[k][1]).read_bytes()).hexdigest()
        row['support_sha256']=related(RUNNERS[k][1])
        if row['status']=='ok' and (d/'run.json').is_file() and k=='Cell2location':
            unstable=[a['section'] for a in get(d/'run.json')['sections'] if not a.get('converged')]
            if unstable:row['unstable_sections']=unstable
        out['methods'].append(row)
        publish([{key:val for key,val in summary.items() if key!='values'} for summary in out['methods']])
    put(p/'compare.json',out)
    put(p/'comparison_status.json',{**out,'methods':[{k:v for k,v in row.items() if k!='values'} for row in out['methods']]})
def files(p):
    for f in ('compare.json','comparison_status.json','methods.json','citations.txt','repeat_comparison.txt'):
        if (p/f).is_file():yield p/f
    for k in RUNNERS:
        d=p/'comparisons'/k
        if not d.exists():continue
        for f in sorted(d.iterdir()):
            if f.is_file() and f.suffix in {'.json','.csv','.log','.txt'} and f.name!='report.json' and not f.is_symlink():yield f
if __name__=='__main__':
    p=Path(sys.argv[1]).resolve()
    try:preflight(p)
    except Exception as e:(p/'error.txt').write_text(str(e),encoding='utf8');raise
